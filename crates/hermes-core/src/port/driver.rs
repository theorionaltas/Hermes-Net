//! Internal full-duplex asynchronous event-loop driver (`PortDriver`) backing [`super::HermesPort`].
//!
//! Concurrency & transmission control architecture:
//! - `PortDriver` owns all mutable per-peer cryptographic state (`PeerSession`, `ReplayFilter`,
//!   `send_seq`, `ReassemblyBuffer`, `PeerTelemetryTracker`) in a single lock-free Actor task.
//! - Pre-encryption outbound scheduling is delegated to [`super::scheduler::OutboundScheduler`],
//!   so stale updates under `FreshnessLatestPerTask` are overwritten **before** `send_seq`
//!   allocation and AEAD sealing.
//! - Outbound physical `Transport::send_packet` I/O runs concurrently in a dedicated writer task
//!   connected via a high-priority control lane (handshakes & encrypted telemetry) and a bounded
//!   `WireBatch` data lane, preserving compile-time [`GuardedPacket<Encrypted>`] typestate.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::{BufMut, Bytes, BytesMut};
use chacha20poly1305::ChaCha20Poly1305;
use hermes_guard::{
    cipher_from_key, Encrypted, GuardError, GuardedPacket, HandshakeSession, NodeIdentity,
    ReplayFilter, SignedHandshakeMessage, HANDSHAKE_MSG_LEN,
};
use hermes_transport::Transport;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tracing::{debug, trace, warn};

use crate::aois::OutboundQueuePolicy;
use crate::error::HermesResult;
use crate::fec::{generate_prefix_fec_shards, FecConfig};
use crate::fragment::{
    split_payload_into_fragments, DeliveryPolicy, ReassembledPacket, ReassemblyBuffer,
};
use crate::packet::{
    PacketHeader, SemanticPacket, SemanticPayload, FLAG_COMPRESSED, FLAG_FEC_PARITY,
    FLAG_FRAGMENTED, FLAG_HANDSHAKE, FLAG_TELEMETRY, PACKET_HEADER_SIZE,
};
use crate::port::scheduler::OutboundScheduler;
use crate::port::{
    HermesPortConfig, HermesPortStats, OutboundRequest, PeerInfo, RuntimeCommand, SendTarget,
};
use crate::telemetry::{LinkMetrics, PeerTelemetryTracker, TelemetryFrame};
use crate::HermesError;

/// Exact wire size of an authenticated handshake frame (`56B header + 105B signed key share`).
const HANDSHAKE_WIRE_LEN: usize = PACKET_HEADER_SIZE + HANDSHAKE_MSG_LEN;

struct TaskAbortGuard(JoinHandle<()>);

impl Drop for TaskAbortGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

enum WireFrame {
    EncryptedData {
        peer_addr: String,
        packet: GuardedPacket<Encrypted>,
        count_message: bool,
    },
    SignedHandshake {
        peer_addr: String,
        frame: Bytes,
    },
}

enum WireBatch {
    Single(WireFrame),
    Many(Vec<WireFrame>),
}

struct PeerSession {
    peer_addr: String,
    peer_node_id: [u8; 32],
    peer_ephemeral_pubkey: [u8; 32],
    peer_handshake_timestamp_ms: u64,
    established_at_ms: u64,
    cached_reply_handshake: Bytes,
    send_cipher: ChaCha20Poly1305,
    recv_cipher: ChaCha20Poly1305,
    send_seq: u64,
    msg_id_counter: u32,
    replay_filter: ReplayFilter,
    reassembler: ReassemblyBuffer,
    telemetry: PeerTelemetryTracker,
}

impl PeerSession {
    /// Allocates the next monotonic AEAD nonce sequence number, refusing wrap-around.
    #[inline]
    fn next_send_seq(&mut self) -> Option<u64> {
        let current = self.send_seq;
        self.send_seq = current.checked_add(1)?;
        Some(current)
    }

    /// Encrypts a [`TelemetryFrame`] under this peer's forward-secret AEAD session key.
    fn seal_telemetry_frame(
        &mut self,
        my_node_id: [u8; 32],
        task_id: u32,
        now: u64,
        frame: &TelemetryFrame,
    ) -> Option<WireFrame> {
        let seq = self.next_send_seq()?;
        let hdr = PacketHeader::new(FLAG_TELEMETRY, task_id, seq, now, my_node_id);
        let plain = GuardedPacket::new(hdr.to_bytes().to_vec(), frame.encode());
        let packet = plain.encrypt(&self.send_cipher, seq).ok()?;
        Some(WireFrame::EncryptedData {
            peer_addr: self.peer_addr.clone(),
            packet,
            count_message: false,
        })
    }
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

/// Prepared outbound transmission unit computed once before multi-peer fan-out.
enum PreparedPayload {
    /// Fits within a single UDP datagram (already LZ4-compressed if `flags & FLAG_COMPRESSED != 0`).
    Single { flags: u8, body: Bytes },
    /// Exceeds MTU threshold; split per-peer with a fresh `msg_id` (plus optional Prefix UEP-FEC).
    Fragmented { flags: u8, encoded: Bytes },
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

async fn emit_wire_frame<T: Transport>(
    transport: &T,
    frame: WireFrame,
    stats: &HermesPortStats,
) {
    match frame {
        WireFrame::EncryptedData {
            peer_addr,
            packet,
            count_message,
        } => {
            if let Err(err) = transmit_encrypted(transport, &peer_addr, packet).await {
                warn!(peer = %peer_addr, %err, "failed sending encrypted packet");
            } else if count_message {
                stats.packets_sent.fetch_add(1, Ordering::Relaxed);
            }
        }
        WireFrame::SignedHandshake { peer_addr, frame } => {
            if let Err(err) = transport.send_packet(&peer_addr, frame).await {
                trace!(peer = %peer_addr, %err, "handshake wire send failed");
            }
        }
    }
}

/// Dedicated outbound wire writer task running concurrently with inbound `recv_packet()`.
///
/// Uses fair `tokio::select!` polling across the control lane (signed handshakes and encrypted
/// telemetry probes/echoes) and the data lane so neither control traffic nor data bursts can
/// starve the other under slow/high-delay transports.
async fn run_wire_writer<T: Transport>(
    transport: Arc<T>,
    mut ctrl_rx: mpsc::Receiver<WireFrame>,
    mut data_rx: mpsc::Receiver<WireBatch>,
    stats: Arc<HermesPortStats>,
) {
    loop {
        tokio::select! {
            maybe_ctrl = ctrl_rx.recv() => {
                match maybe_ctrl {
                    Some(frame) => emit_wire_frame(transport.as_ref(), frame, &stats).await,
                    None => break,
                }
            }

            maybe_batch = data_rx.recv() => {
                match maybe_batch {
                    Some(WireBatch::Single(frame)) => {
                        emit_wire_frame(transport.as_ref(), frame, &stats).await;
                    }
                    Some(WireBatch::Many(frames)) => {
                        for frame in frames {
                            // Interleave at most one urgent control frame per fragment (no starvation).
                            if let Ok(ctrl) = ctrl_rx.try_recv() {
                                emit_wire_frame(transport.as_ref(), ctrl, &stats).await;
                            }
                            emit_wire_frame(transport.as_ref(), frame, &stats).await;
                        }
                    }
                    None => break,
                }
            }
        }
    }
}

/// Self-contained background driver owning transport recv I/O, multi-peer cryptographic sessions,
/// pre-encryption scheduling, Prefix UEP-FEC, encrypted telemetry, and reassembly timers.
pub(super) struct PortDriver<T: Transport> {
    transport: Arc<T>,
    ctrl_wire_tx: mpsc::Sender<WireFrame>,
    data_wire_tx: mpsc::Sender<WireBatch>,
    _writer_guard: TaskAbortGuard,
    local_addr: String,
    config: HermesPortConfig,
    my_node_id: [u8; 32],
    subscribed_tasks: HashSet<u32>,
    pending_dials: HashMap<String, PendingHandshake>,
    peers: HashMap<[u8; 32], PeerSession>,
    scheduler: OutboundScheduler,
    cmd_rx: mpsc::Receiver<RuntimeCommand>,
    inbound_tx: mpsc::Sender<SemanticPacket>,
    ready_count_tx: watch::Sender<usize>,
    peer_list: Arc<RwLock<Vec<PeerInfo>>>,
    link_metrics: Arc<RwLock<Vec<LinkMetrics>>>,
    stats: Arc<HermesPortStats>,
}

impl<T: Transport> PortDriver<T> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        transport: T,
        local_addr: String,
        config: HermesPortConfig,
        cmd_rx: mpsc::Receiver<RuntimeCommand>,
        inbound_tx: mpsc::Sender<SemanticPacket>,
        ready_count_tx: watch::Sender<usize>,
        peer_list: Arc<RwLock<Vec<PeerInfo>>>,
        link_metrics: Arc<RwLock<Vec<LinkMetrics>>>,
        stats: Arc<HermesPortStats>,
    ) -> Self {
        let my_node_id = config.identity.node_id();
        let scheduler = OutboundScheduler::new(config.queue_policy, config.channel_capacity);
        let mut subscribed_tasks = HashSet::new();
        subscribed_tasks.insert(config.task_id);
        subscribed_tasks.extend(config.extra_task_ids.iter().copied());

        let transport = Arc::new(transport);
        let (ctrl_wire_tx, ctrl_wire_rx) = mpsc::channel(128);
        let data_writer_capacity = match config.queue_policy {
            OutboundQueuePolicy::Fifo => config.channel_capacity.max(256),
            OutboundQueuePolicy::FreshnessLatestPerTask => 2,
        };
        let (data_wire_tx, data_wire_rx) = mpsc::channel(data_writer_capacity);
        let writer_handle = tokio::spawn(run_wire_writer(
            Arc::clone(&transport),
            ctrl_wire_rx,
            data_wire_rx,
            Arc::clone(&stats),
        ));

        Self {
            transport,
            ctrl_wire_tx,
            data_wire_tx,
            _writer_guard: TaskAbortGuard(writer_handle),
            local_addr,
            config,
            my_node_id,
            subscribed_tasks,
            pending_dials: HashMap::new(),
            peers: HashMap::new(),
            scheduler,
            cmd_rx,
            inbound_tx,
            ready_count_tx,
            peer_list,
            link_metrics,
            stats,
        }
    }

    pub(super) async fn run(mut self) {
        let initial_peers = self.config.peer_addrs.clone();
        for peer_addr in initial_peers {
            self.start_dial(peer_addr);
        }

        let mut retry_tick = tokio::time::interval(self.config.handshake_retry_interval);
        retry_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        let mut reassembly_tick = tokio::time::interval(Duration::from_millis(10));
        reassembly_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        let telemetry_enabled = self.config.telemetry_interval.is_some();
        let telemetry_dur = self
            .config
            .telemetry_interval
            .unwrap_or(Duration::from_secs(60))
            .max(Duration::from_millis(20));
        let mut telemetry_tick = tokio::time::interval_at(
            tokio::time::Instant::now() + telemetry_dur,
            telemetry_dur,
        );
        telemetry_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            let has_pending_dials = !self.pending_dials.is_empty();
            let has_inflight_fragments =
                self.peers.values().any(|p| p.reassembler.inflight_len() > 0);
            let has_ready_scheduled = self.scheduler.has_ready();
            let has_active_peers = !self.peers.is_empty();

            // Fair (non-biased) select ensures a sustained inbound UDP flood cannot starve
            // outbound commands, writer backpressure relief, reassembly timers, or telemetry.
            tokio::select! {
                recv_res = self.transport.recv_packet() => {
                    match recv_res {
                        Ok((src_addr, raw)) => self.handle_datagram(&src_addr, raw),
                        Err(err) => warn!(%err, "transport recv error"),
                    }
                }

                maybe_cmd = self.cmd_rx.recv() => {
                    let Some(cmd) = maybe_cmd else {
                        debug!("HermesPort command channel closed; stopping background driver");
                        break;
                    };
                    self.handle_command(cmd);
                }

                Ok(permit) = self.data_wire_tx.clone().reserve_owned(), if has_ready_scheduled => {
                    if let Some(req) = self.scheduler.pop_ready() {
                        self.send_with_permit(&req, permit);
                    }
                }

                _ = retry_tick.tick(), if has_pending_dials => {
                    for (peer_addr, pending) in &self.pending_dials {
                        let _ = self.ctrl_wire_tx.try_send(WireFrame::SignedHandshake {
                            peer_addr: peer_addr.clone(),
                            frame: pending.cached_frame.clone(),
                        });
                    }
                }

                _ = reassembly_tick.tick(), if has_inflight_fragments => {
                    self.flush_expired_fragments();
                }

                _ = telemetry_tick.tick(), if telemetry_enabled && has_active_peers => {
                    self.send_telemetry_probes();
                }
            }
        }
    }

    fn start_dial(&mut self, peer_addr: String) {
        let hs = PendingHandshake::create(&self.config.identity, self.config.task_id, true);
        let frame = hs.cached_frame.clone();
        self.pending_dials.insert(peer_addr.clone(), hs);
        let _ = self.ctrl_wire_tx.try_send(WireFrame::SignedHandshake {
            peer_addr,
            frame,
        });
    }

    fn handle_command(&mut self, cmd: RuntimeCommand) {
        match cmd {
            RuntimeCommand::AddPeer(new_peer) => self.start_dial(new_peer),
            RuntimeCommand::RemovePeer(node_id) => {
                if let Some(removed) = self.peers.remove(&node_id) {
                    self.pending_dials.remove(&removed.peer_addr);
                    self.sync_peer_view();
                    self.sync_link_metrics();
                }
            }
            RuntimeCommand::SubscribeTask(tid) => {
                self.subscribed_tasks.insert(tid);
            }
            RuntimeCommand::UnsubscribeTask(tid) => {
                self.subscribed_tasks.remove(&tid);
            }
            RuntimeCommand::Send(req) => self.dispatch_outbound(req),
        }
    }

    fn handle_datagram(&mut self, src_addr: &str, raw: Bytes) {
        if raw.len() < PACKET_HEADER_SIZE {
            self.stats
                .packets_dropped_malformed
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, len = raw.len(), "dropped short datagram");
            return;
        }

        let header = match PacketHeader::from_bytes(&raw) {
            Ok(h) => h,
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed header");
                return;
            }
        };

        // Telemetry control frames are authenticated per-peer and bypass task_id filtering.
        if !header.is_telemetry() && !self.subscribed_tasks.contains(&header.task_id) {
            self.stats
                .packets_dropped_malformed
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, got = header.task_id, "dropped unsubscribed task_id");
            return;
        }

        if header.is_handshake() {
            self.handle_inbound_handshake(src_addr, &header, &raw);
        } else {
            self.handle_inbound_data(src_addr, &header, raw);
        }
    }

    fn handle_inbound_handshake(
        &mut self,
        src_addr: &str,
        header: &PacketHeader,
        raw: &[u8],
    ) {
        if raw.len() != HANDSHAKE_WIRE_LEN {
            self.stats
                .packets_dropped_malformed
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, len = raw.len(), "dropped invalid handshake length");
            return;
        }

        let now = now_ms();
        if now.abs_diff(header.timestamp_ms) > self.config.max_time_drift_ms {
            self.stats
                .packets_dropped_replay
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, "dropped handshake exceeding clock drift");
            return;
        }

        let signed_msg = match SignedHandshakeMessage::decode(&raw[PACKET_HEADER_SIZE..]) {
            Ok(m) => m,
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed handshake payload");
                return;
            }
        };

        if signed_msg.timestamp_ms != header.timestamp_ms {
            self.stats
                .packets_dropped_crypto
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, "dropped handshake with mismatched header/body timestamp");
            return;
        }

        let peer_ephemeral = match signed_msg.verify(&header.source_node) {
            Ok(pk) => pk,
            Err(err) => {
                self.stats
                    .packets_dropped_crypto
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped unauthenticated handshake");
                return;
            }
        };

        if let Some(active) = self.peers.get_mut(&header.source_node) {
            if active.peer_ephemeral_pubkey == signed_msg.ephemeral_pubkey {
                active.peer_addr = src_addr.to_string();
                self.pending_dials.remove(src_addr);
                let _ = self.ctrl_wire_tx.try_send(WireFrame::SignedHandshake {
                    peer_addr: src_addr.to_string(),
                    frame: active.cached_reply_handshake.clone(),
                });
                return;
            }

            if header.timestamp_ms < active.peer_handshake_timestamp_ms {
                self.stats
                    .packets_dropped_replay
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, "dropped stale re-handshake attempt");
                return;
            }
        }

        let hs = self.pending_dials.remove(src_addr).unwrap_or_else(|| {
            PendingHandshake::create(&self.config.identity, header.task_id, false)
        });
        let reply_frame = hs.cached_frame.clone();

        // Deterministic antisymmetric initiator/responder tie-break prevents concurrent dial deadlocks.
        let is_initiator =
            (self.my_node_id, self.local_addr.as_str()) > (header.source_node, src_addr);

        let keys = match hs.session.try_derive_keys(&peer_ephemeral, is_initiator) {
            Ok(k) => k,
            Err(err) => {
                self.stats
                    .packets_dropped_crypto
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped non-contributory handshake key share");
                return;
            }
        };

        let _ = self.ctrl_wire_tx.try_send(WireFrame::SignedHandshake {
            peer_addr: src_addr.to_string(),
            frame: reply_frame.clone(),
        });

        let session = PeerSession {
            peer_addr: src_addr.to_string(),
            peer_node_id: header.source_node,
            peer_ephemeral_pubkey: signed_msg.ephemeral_pubkey,
            peer_handshake_timestamp_ms: header.timestamp_ms,
            established_at_ms: now,
            cached_reply_handshake: reply_frame,
            send_cipher: cipher_from_key(&keys.send_key),
            recv_cipher: cipher_from_key(&keys.recv_key),
            send_seq: 1,
            msg_id_counter: 1,
            replay_filter: ReplayFilter::new(self.config.max_time_drift_ms),
            reassembler: ReassemblyBuffer::new(self.config.delivery_policy, 64),
            telemetry: PeerTelemetryTracker::new(),
        };

        self.peers.insert(header.source_node, session);
        self.stats
            .handshakes_completed
            .fetch_add(1, Ordering::Relaxed);
        self.sync_peer_view();
        self.sync_link_metrics();
        debug!(
            src_addr,
            is_initiator,
            active_peers = self.peers.len(),
            "HermesPort forward-secret peer session established"
        );

        self.flush_ready_outbound();
    }

    fn handle_inbound_data(&mut self, src_addr: &str, header: &PacketHeader, raw: Bytes) {
        let Some(peer) = self.peers.get_mut(&header.source_node) else {
            self.stats
                .packets_dropped_crypto
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, "dropped data packet from unknown/unauthenticated node_id");
            return;
        };

        let now = now_ms();
        let (verified_header, body) = match SemanticPacket::open_body_from_wire(
            raw,
            &peer.recv_cipher,
            &mut peer.replay_filter,
            now,
        ) {
            Ok(opened) => opened,
            Err(HermesError::Guard(
                GuardError::ReplayDetected { .. } | GuardError::TimeDriftExceeded { .. },
            )) => {
                self.stats
                    .packets_dropped_replay
                    .fetch_add(1, Ordering::Relaxed);
                debug!(
                    src_addr,
                    seq = header.sequence_id,
                    "silently dropped replayed/drifted packet"
                );
                return;
            }
            Err(err) => {
                self.stats
                    .packets_dropped_crypto
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "silently dropped tampered/unauthenticated packet");
                return;
            }
        };

        // Observe authenticated sequence number across all encrypted peer frames.
        peer.telemetry
            .record_inbound_seq(verified_header.sequence_id);

        if verified_header.is_telemetry() {
            self.handle_inbound_telemetry(src_addr, header.source_node, &body, now);
        } else if verified_header.is_fec_parity() {
            self.handle_inbound_fec_parity(src_addr, &verified_header, body);
        } else if verified_header.is_fragmented() {
            self.handle_inbound_fragment(src_addr, &verified_header, body);
        } else {
            self.handle_inbound_single_payload(src_addr, verified_header, body);
        }
    }

    fn handle_inbound_telemetry(
        &mut self,
        src_addr: &str,
        peer_node_id: [u8; 32],
        body: &[u8],
        now: u64,
    ) {
        let frame = match TelemetryFrame::decode(body) {
            Ok(f) => f,
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed telemetry frame");
                return;
            }
        };

        let Some(peer) = self.peers.get_mut(&peer_node_id) else {
            return;
        };

        if !frame.is_echo {
            let echo = peer.telemetry.build_echo(&frame);
            if let Some(wire) =
                peer.seal_telemetry_frame(self.my_node_id, self.config.task_id, now, &echo)
            {
                let _ = self.ctrl_wire_tx.try_send(wire);
            }
        } else {
            peer.telemetry.record_echo(&frame, now);
            self.sync_link_metrics();
        }
    }

    fn handle_inbound_fec_parity(
        &mut self,
        src_addr: &str,
        verified_header: &PacketHeader,
        body: Bytes,
    ) {
        let Some(peer) = self.peers.get_mut(&verified_header.source_node) else {
            return;
        };
        match peer
            .reassembler
            .insert_fec_parity(verified_header, body, Instant::now())
        {
            Ok(Some(reassembled)) => self.deliver_reassembled(reassembled),
            Ok(None) => {}
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed FEC parity shard");
            }
        }
    }

    fn handle_inbound_fragment(
        &mut self,
        src_addr: &str,
        verified_header: &PacketHeader,
        body: Bytes,
    ) {
        let Some(peer) = self.peers.get_mut(&verified_header.source_node) else {
            return;
        };
        match peer
            .reassembler
            .insert(verified_header, body, Instant::now())
        {
            Ok(Some(reassembled)) => self.deliver_reassembled(reassembled),
            Ok(None) => {}
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed fragment");
            }
        }
    }

    fn handle_inbound_single_payload(
        &self,
        src_addr: &str,
        verified_header: PacketHeader,
        body: Bytes,
    ) {
        match SemanticPayload::decode(body) {
            Ok(payload) => {
                self.stats.packets_received.fetch_add(1, Ordering::Relaxed);
                let pkt = SemanticPacket {
                    header: verified_header,
                    payload,
                };
                if self.inbound_tx.try_send(pkt).is_err() {
                    warn!("HermesPort inbound channel full; dropping decrypted packet");
                }
            }
            Err(err) => {
                self.stats
                    .packets_dropped_malformed
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "dropped malformed semantic payload");
            }
        }
    }

    fn deliver_reassembled(&self, reassembled: ReassembledPacket) {
        self.stats.packets_received.fetch_add(1, Ordering::Relaxed);
        if reassembled.is_partial {
            self.stats
                .partial_packets_delivered
                .fetch_add(1, Ordering::Relaxed);
        }
        if reassembled.fec_recovered_fragments > 0 {
            self.stats
                .fec_fragments_recovered
                .fetch_add(reassembled.fec_recovered_fragments as u64, Ordering::Relaxed);
        }
        if self.inbound_tx.try_send(reassembled.packet).is_err() {
            warn!("HermesPort inbound channel full; dropping reassembled packet");
        }
    }

    fn flush_expired_fragments(&mut self) {
        let now = Instant::now();
        let mut delivered_all = Vec::new();
        for peer in self.peers.values_mut() {
            delivered_all.extend(peer.reassembler.flush_expired(now));
        }
        for item in delivered_all {
            self.deliver_reassembled(item);
        }
    }

    fn send_telemetry_probes(&mut self) {
        let ts = now_ms();
        let my_id = self.my_node_id;
        let task_id = self.config.task_id;
        for peer in self.peers.values_mut() {
            let probe = peer.telemetry.build_probe(ts);
            if let Some(wire) = peer.seal_telemetry_frame(my_id, task_id, ts, &probe) {
                let _ = self.ctrl_wire_tx.try_send(wire);
            }
        }
        self.sync_link_metrics();
    }

    fn can_deliver(&self, target: &SendTarget) -> bool {
        match target {
            SendTarget::Broadcast => !self.peers.is_empty(),
            SendTarget::Peer(id) => self.peers.contains_key(id),
        }
    }

    fn flush_ready_outbound(&mut self) {
        let peers = &self.peers;
        let deliverable = self.scheduler.drain_deliverable_pending(|target| match target {
            SendTarget::Broadcast => !peers.is_empty(),
            SendTarget::Peer(id) => peers.contains_key(id),
        });
        for req in deliverable {
            self.schedule_or_send_ready(req);
        }
    }

    fn dispatch_outbound(&mut self, req: OutboundRequest) {
        if !self.can_deliver(&req.target) {
            if self.scheduler.push_pending_handshake(req).superseded_stale {
                self.stats
                    .packets_superseded_stale
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        self.schedule_or_send_ready(req);
    }

    fn schedule_or_send_ready(&mut self, req: OutboundRequest) {
        // Fast path: when no requests are backed up and the writer has immediate capacity,
        // encrypt and hand off directly without touching any staging queue.
        if !self.scheduler.has_ready() {
            if let Ok(permit) = self.data_wire_tx.clone().try_reserve_owned() {
                self.send_with_permit(&req, permit);
                return;
            }
        }

        if self.scheduler.push_ready(req).superseded_stale {
            self.stats
                .packets_superseded_stale
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Encodes and optionally LZ4-compresses the payload ONCE before sealing per peer.
    fn prepare_outbound(&self, req: &OutboundRequest) -> Option<PreparedPayload> {
        let encoded = match req.payload.encode() {
            Ok(b) => b,
            Err(err) => {
                warn!(%err, "failed encoding SemanticPayload");
                return None;
            }
        };

        let want_compress = (req.flags & FLAG_COMPRESSED) != 0;

        if encoded.len() <= self.config.max_fragment_payload {
            if want_compress {
                let compressed = lz4_flex::block::compress_prepend_size(&encoded);
                if compressed.len() < encoded.len() {
                    return Some(PreparedPayload::Single {
                        flags: req.flags,
                        body: Bytes::from(compressed),
                    });
                }
            }
            return Some(PreparedPayload::Single {
                flags: req.flags & !FLAG_COMPRESSED,
                body: encoded,
            });
        }

        // Large payload: if CompleteOnly and compression requested, check if LZ4 fits in 1 frame.
        if want_compress
            && matches!(self.config.delivery_policy, DeliveryPolicy::CompleteOnly { .. })
        {
            let compressed = lz4_flex::block::compress_prepend_size(&encoded);
            if compressed.len() <= self.config.max_fragment_payload {
                return Some(PreparedPayload::Single {
                    flags: req.flags,
                    body: Bytes::from(compressed),
                });
            }
        }

        Some(PreparedPayload::Fragmented {
            flags: (req.flags & !FLAG_COMPRESSED) | FLAG_FRAGMENTED,
            encoded,
        })
    }

    fn send_with_permit(&mut self, req: &OutboundRequest, permit: mpsc::OwnedPermit<WireBatch>) {
        let Some(prepared) = self.prepare_outbound(req) else {
            return;
        };
        let ts = now_ms();
        let my_node_id = self.my_node_id;
        let max_frag = self.config.max_fragment_payload;
        let fec_config = self.config.fec_config;

        let batch = match req.target {
            SendTarget::Peer(target_id) => self.peers.get_mut(&target_id).and_then(|peer| {
                build_peer_wire_batch(
                    my_node_id,
                    max_frag,
                    fec_config,
                    peer,
                    req.task_id,
                    ts,
                    &prepared,
                )
            }),
            SendTarget::Broadcast if self.peers.len() == 1 => {
                self.peers.values_mut().next().and_then(|peer| {
                    build_peer_wire_batch(
                        my_node_id,
                        max_frag,
                        fec_config,
                        peer,
                        req.task_id,
                        ts,
                        &prepared,
                    )
                })
            }
            SendTarget::Broadcast => {
                let mut frames = Vec::with_capacity(self.peers.len());
                for peer in self.peers.values_mut() {
                    if let Some(peer_batch) = build_peer_wire_batch(
                        my_node_id,
                        max_frag,
                        fec_config,
                        peer,
                        req.task_id,
                        ts,
                        &prepared,
                    ) {
                        match peer_batch {
                            WireBatch::Single(f) => frames.push(f),
                            WireBatch::Many(mut v) => frames.append(&mut v),
                        }
                    }
                }
                (!frames.is_empty()).then_some(WireBatch::Many(frames))
            }
        };

        if let Some(batch) = batch {
            permit.send(batch);
        }
    }

    fn sync_peer_view(&self) {
        let snapshot: Vec<PeerInfo> = self
            .peers
            .values()
            .map(|p| PeerInfo {
                node_id: p.peer_node_id,
                peer_addr: p.peer_addr.clone(),
                established_at_ms: p.established_at_ms,
            })
            .collect();
        let count = snapshot.len();
        if let Ok(mut guard) = self.peer_list.write() {
            *guard = snapshot;
        }
        self.stats
            .active_peers
            .store(count as u64, Ordering::Relaxed);
        let _ = self.ready_count_tx.send(count);
    }

    fn sync_link_metrics(&self) {
        let backlog = self.scheduler.ready_backlog();
        let snapshot: Vec<LinkMetrics> = self
            .peers
            .values()
            .map(|p| p.telemetry.metrics(p.peer_node_id, backlog))
            .collect();
        if let Ok(mut guard) = self.link_metrics.write() {
            *guard = snapshot;
        }
    }
}

fn build_peer_wire_batch(
    my_node_id: [u8; 32],
    max_fragment_payload: usize,
    fec_config: Option<FecConfig>,
    peer: &mut PeerSession,
    task_id: u32,
    ts: u64,
    prepared: &PreparedPayload,
) -> Option<WireBatch> {
    match prepared {
        PreparedPayload::Single { flags, body } => {
            let Some(seq) = peer.next_send_seq() else {
                warn!(peer = %peer.peer_addr, "AEAD sequence space exhausted; re-handshake required");
                return None;
            };
            let header = PacketHeader::new(*flags, task_id, seq, ts, my_node_id);
            let plain = GuardedPacket::new(header.to_bytes().to_vec(), body.clone());
            match plain.encrypt(&peer.send_cipher, seq) {
                Ok(encrypted) => Some(WireBatch::Single(WireFrame::EncryptedData {
                    peer_addr: peer.peer_addr.clone(),
                    packet: encrypted,
                    count_message: true,
                })),
                Err(err) => {
                    warn!(%err, "failed encrypting SemanticPacket");
                    None
                }
            }
        }
        PreparedPayload::Fragmented { flags, encoded } => {
            let msg_id = peer.msg_id_counter;
            peer.msg_id_counter = peer.msg_id_counter.wrapping_add(1);
            let frags = match split_payload_into_fragments(msg_id, encoded, max_fragment_payload) {
                Ok(f) => f,
                Err(err) => {
                    warn!(%err, "failed fragmenting large SemanticPayload");
                    return None;
                }
            };

            let parity_shards = match fec_config {
                Some(cfg) => {
                    match generate_prefix_fec_shards(msg_id, encoded, max_fragment_payload, cfg) {
                        Ok(p) => p,
                        Err(err) => {
                            warn!(%err, "failed generating Prefix UEP-FEC parity shards");
                            Vec::new()
                        }
                    }
                }
                None => Vec::new(),
            };

            let mut frames = Vec::with_capacity(frags.len() + parity_shards.len());
            let last_idx = frags.len().saturating_sub(1);

            for (idx, frag_chunk) in frags.into_iter().enumerate() {
                let Some(seq) = peer.next_send_seq() else {
                    warn!(peer = %peer.peer_addr, "AEAD sequence space exhausted during fragmentation");
                    return None;
                };
                let header = PacketHeader::new(*flags, task_id, seq, ts, my_node_id);
                let plain = GuardedPacket::new(header.to_bytes().to_vec(), frag_chunk);
                match plain.encrypt(&peer.send_cipher, seq) {
                    Ok(encrypted) => frames.push(WireFrame::EncryptedData {
                        peer_addr: peer.peer_addr.clone(),
                        packet: encrypted,
                        count_message: idx == last_idx,
                    }),
                    Err(err) => {
                        warn!(%err, "failed encrypting fragment");
                        return None;
                    }
                }
            }

            let parity_flags = (*flags & !FLAG_FRAGMENTED) | FLAG_FEC_PARITY;
            for parity_chunk in parity_shards {
                let Some(seq) = peer.next_send_seq() else {
                    warn!(peer = %peer.peer_addr, "AEAD sequence space exhausted during FEC parity");
                    return None;
                };
                let header = PacketHeader::new(parity_flags, task_id, seq, ts, my_node_id);
                let plain = GuardedPacket::new(header.to_bytes().to_vec(), parity_chunk);
                match plain.encrypt(&peer.send_cipher, seq) {
                    Ok(encrypted) => frames.push(WireFrame::EncryptedData {
                        peer_addr: peer.peer_addr.clone(),
                        packet: encrypted,
                        count_message: false,
                    }),
                    Err(err) => {
                        warn!(%err, "failed encrypting FEC parity shard");
                        return None;
                    }
                }
            }

            (!frames.is_empty()).then_some(WireBatch::Many(frames))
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
