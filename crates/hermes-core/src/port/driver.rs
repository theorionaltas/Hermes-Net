//! Internal full-duplex asynchronous event-loop driver (`PortDriver`) backing [`super::HermesPort`].
//!
//! Concurrency architecture:
//! - `PortDriver` owns all mutable per-peer cryptographic state (`PeerSession`, `ReplayFilter`,
//!   `send_seq`, `ReassemblyBuffer`) in a single lock-free Actor task.
//! - Outbound physical `Transport::send_packet` I/O runs concurrently in a dedicated writer task
//!   connected via a bounded `WireFrame` channel, so large multi-peer fragmented broadcasts or
//!   slow/lossy outbound links never stall inbound `Transport::recv_packet` processing.
//! - Compile-time Typestate is preserved across the writer channel: data frames can only enter
//!   `wire_tx` as [`GuardedPacket<Encrypted>`].

use std::collections::{HashMap, HashSet, VecDeque};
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

use crate::error::HermesResult;
use crate::fragment::{split_payload_into_fragments, DeliveryPolicy, ReassemblyBuffer};
use crate::packet::{
    PacketHeader, SemanticPacket, SemanticPayload, FLAG_COMPRESSED, FLAG_FRAGMENTED,
    FLAG_HANDSHAKE, PACKET_HEADER_SIZE,
};
use crate::port::{
    HermesPortConfig, HermesPortStats, OutboundRequest, PeerInfo, RuntimeCommand, SendTarget,
};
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
}

impl PeerSession {
    /// Allocates the next monotonic AEAD nonce sequence number, refusing wrap-around.
    #[inline]
    fn next_send_seq(&mut self) -> Option<u64> {
        let current = self.send_seq;
        self.send_seq = current.checked_add(1)?;
        Some(current)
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
    /// Exceeds MTU threshold; split per-peer with a fresh `msg_id`.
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

/// Dedicated outbound wire writer task running concurrently with inbound `recv_packet()`.
async fn run_wire_writer<T: Transport>(
    transport: Arc<T>,
    mut wire_rx: mpsc::Receiver<WireFrame>,
    stats: Arc<HermesPortStats>,
) {
    while let Some(frame) = wire_rx.recv().await {
        match frame {
            WireFrame::EncryptedData {
                peer_addr,
                packet,
                count_message,
            } => {
                if let Err(err) = transmit_encrypted(transport.as_ref(), &peer_addr, packet).await {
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
}

/// Self-contained background driver owning transport recv I/O, multi-peer cryptographic sessions,
/// selective outbound queueing, and fragment reassembly timers.
pub(super) struct PortDriver<T: Transport> {
    transport: Arc<T>,
    wire_tx: mpsc::Sender<WireFrame>,
    _writer_guard: TaskAbortGuard,
    local_addr: String,
    config: HermesPortConfig,
    my_node_id: [u8; 32],
    max_pending_outbound: usize,
    subscribed_tasks: HashSet<u32>,
    pending_dials: HashMap<String, PendingHandshake>,
    peers: HashMap<[u8; 32], PeerSession>,
    outbound_queue: VecDeque<OutboundRequest>,
    cmd_rx: mpsc::Receiver<RuntimeCommand>,
    inbound_tx: mpsc::Sender<SemanticPacket>,
    ready_count_tx: watch::Sender<usize>,
    peer_list: Arc<RwLock<Vec<PeerInfo>>>,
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
        stats: Arc<HermesPortStats>,
    ) -> Self {
        let my_node_id = config.identity.node_id();
        let max_pending_outbound = config.channel_capacity.max(16);
        let mut subscribed_tasks = HashSet::new();
        subscribed_tasks.insert(config.task_id);
        subscribed_tasks.extend(config.extra_task_ids.iter().copied());

        let transport = Arc::new(transport);
        let writer_capacity = config.channel_capacity.max(256) * 4;
        let (wire_tx, wire_rx) = mpsc::channel(writer_capacity);
        let writer_handle = tokio::spawn(run_wire_writer(
            Arc::clone(&transport),
            wire_rx,
            Arc::clone(&stats),
        ));

        Self {
            transport,
            wire_tx,
            _writer_guard: TaskAbortGuard(writer_handle),
            local_addr,
            config,
            my_node_id,
            max_pending_outbound,
            subscribed_tasks,
            pending_dials: HashMap::new(),
            peers: HashMap::new(),
            outbound_queue: VecDeque::new(),
            cmd_rx,
            inbound_tx,
            ready_count_tx,
            peer_list,
            stats,
        }
    }

    pub(super) async fn run(mut self) {
        // Initiate handshakes to all configured initial peers immediately.
        let initial_peers = self.config.peer_addrs.clone();
        for peer_addr in initial_peers {
            self.start_dial(peer_addr);
        }

        let mut retry_tick = tokio::time::interval(self.config.handshake_retry_interval);
        retry_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        let mut reassembly_tick = tokio::time::interval(Duration::from_millis(10));
        reassembly_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            let has_pending_dials = !self.pending_dials.is_empty();
            let has_inflight_fragments =
                self.peers.values().any(|p| p.reassembler.inflight_len() > 0);

            tokio::select! {
                biased;

                recv_res = self.transport.recv_packet() => {
                    match recv_res {
                        Ok((src_addr, raw)) => self.handle_datagram(&src_addr, raw).await,
                        Err(err) => warn!(%err, "transport recv error"),
                    }
                }

                maybe_cmd = self.cmd_rx.recv() => {
                    let Some(cmd) = maybe_cmd else {
                        debug!("HermesPort command channel closed; stopping background driver");
                        break;
                    };
                    self.handle_command(cmd).await;
                }

                _ = retry_tick.tick(), if has_pending_dials => {
                    for (peer_addr, pending) in &self.pending_dials {
                        let _ = self.wire_tx.try_send(WireFrame::SignedHandshake {
                            peer_addr: peer_addr.clone(),
                            frame: pending.cached_frame.clone(),
                        });
                    }
                }

                _ = reassembly_tick.tick(), if has_inflight_fragments => {
                    self.flush_expired_fragments();
                }
            }
        }
    }

    fn start_dial(&mut self, peer_addr: String) {
        let hs = PendingHandshake::create(&self.config.identity, self.config.task_id, true);
        let frame = hs.cached_frame.clone();
        self.pending_dials.insert(peer_addr.clone(), hs);
        let _ = self.wire_tx.try_send(WireFrame::SignedHandshake {
            peer_addr,
            frame,
        });
    }

    async fn handle_command(&mut self, cmd: RuntimeCommand) {
        match cmd {
            RuntimeCommand::AddPeer(new_peer) => self.start_dial(new_peer),
            RuntimeCommand::RemovePeer(node_id) => {
                if let Some(removed) = self.peers.remove(&node_id) {
                    self.pending_dials.remove(&removed.peer_addr);
                    self.sync_peer_view();
                }
            }
            RuntimeCommand::SubscribeTask(tid) => {
                self.subscribed_tasks.insert(tid);
            }
            RuntimeCommand::UnsubscribeTask(tid) => {
                self.subscribed_tasks.remove(&tid);
            }
            RuntimeCommand::Send(req) => self.dispatch_outbound(req).await,
        }
    }

    async fn handle_datagram(&mut self, src_addr: &str, raw: Bytes) {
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

        if !self.subscribed_tasks.contains(&header.task_id) {
            self.stats
                .packets_dropped_malformed
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, got = header.task_id, "dropped unsubscribed task_id");
            return;
        }

        if header.is_handshake() {
            self.handle_inbound_handshake(src_addr, &header, &raw).await;
        } else {
            self.handle_inbound_data(src_addr, &header, raw);
        }
    }

    async fn handle_inbound_handshake(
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
                let _ = self.wire_tx.try_send(WireFrame::SignedHandshake {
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

        let _ = self.wire_tx.try_send(WireFrame::SignedHandshake {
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
        };

        self.peers.insert(header.source_node, session);
        self.stats
            .handshakes_completed
            .fetch_add(1, Ordering::Relaxed);
        self.sync_peer_view();
        debug!(
            src_addr,
            is_initiator,
            active_peers = self.peers.len(),
            "HermesPort forward-secret peer session established"
        );

        self.flush_ready_outbound().await;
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
        match SemanticPacket::open_body_from_wire(
            raw,
            &peer.recv_cipher,
            &mut peer.replay_filter,
            now,
        ) {
            Ok((verified_header, body)) => {
                if verified_header.is_fragmented() {
                    match peer
                        .reassembler
                        .insert(&verified_header, body, Instant::now())
                    {
                        Ok(Some(reassembled)) => {
                            self.stats.packets_received.fetch_add(1, Ordering::Relaxed);
                            if reassembled.is_partial {
                                self.stats
                                    .partial_packets_delivered
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            if self.inbound_tx.try_send(reassembled.packet).is_err() {
                                warn!("HermesPort inbound channel full; dropping reassembled packet");
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            self.stats
                                .packets_dropped_malformed
                                .fetch_add(1, Ordering::Relaxed);
                            debug!(src_addr, %err, "dropped malformed fragment");
                        }
                    }
                } else {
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
            }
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
            }
            Err(err) => {
                self.stats
                    .packets_dropped_crypto
                    .fetch_add(1, Ordering::Relaxed);
                debug!(src_addr, %err, "silently dropped tampered/unauthenticated packet");
            }
        }
    }

    fn flush_expired_fragments(&mut self) {
        let now = Instant::now();
        for peer in self.peers.values_mut() {
            let delivered = peer.reassembler.flush_expired(now);
            for item in delivered {
                self.stats.packets_received.fetch_add(1, Ordering::Relaxed);
                if item.is_partial {
                    self.stats
                        .partial_packets_delivered
                        .fetch_add(1, Ordering::Relaxed);
                }
                if self.inbound_tx.try_send(item.packet).is_err() {
                    warn!("HermesPort inbound channel full; dropping partial reassembled packet");
                }
            }
        }
    }

    fn can_deliver(&self, target: &SendTarget) -> bool {
        match target {
            SendTarget::Broadcast => !self.peers.is_empty(),
            SendTarget::Peer(id) => self.peers.contains_key(id),
        }
    }

    /// Selectively flushes only queued outbound requests whose target peer(s) are now established,
    /// preserving targeted unicasts for peers whose handshakes are still in flight.
    async fn flush_ready_outbound(&mut self) {
        let count = self.outbound_queue.len();
        for _ in 0..count {
            let Some(req) = self.outbound_queue.pop_front() else {
                break;
            };
            if self.can_deliver(&req.target) {
                self.dispatch_outbound_immediate(&req).await;
            } else {
                self.outbound_queue.push_back(req);
            }
        }
    }

    async fn dispatch_outbound(&mut self, req: OutboundRequest) {
        if !self.can_deliver(&req.target) {
            if self.outbound_queue.len() >= self.max_pending_outbound {
                self.outbound_queue.pop_front();
            }
            self.outbound_queue.push_back(req);
            return;
        }
        self.dispatch_outbound_immediate(&req).await;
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

    async fn dispatch_outbound_immediate(&mut self, req: &OutboundRequest) {
        let Some(prepared) = self.prepare_outbound(req) else {
            return;
        };
        let ts = now_ms();

        match req.target {
            SendTarget::Peer(target_id) => {
                if let Some(peer) = self.peers.get_mut(&target_id) {
                    enqueue_prepared_for_peer(
                        &self.wire_tx,
                        self.my_node_id,
                        self.config.max_fragment_payload,
                        peer,
                        req.task_id,
                        ts,
                        &prepared,
                    )
                    .await;
                }
            }
            SendTarget::Broadcast => {
                for peer in self.peers.values_mut() {
                    enqueue_prepared_for_peer(
                        &self.wire_tx,
                        self.my_node_id,
                        self.config.max_fragment_payload,
                        peer,
                        req.task_id,
                        ts,
                        &prepared,
                    )
                    .await;
                }
            }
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
}

async fn enqueue_prepared_for_peer(
    wire_tx: &mpsc::Sender<WireFrame>,
    my_node_id: [u8; 32],
    max_fragment_payload: usize,
    peer: &mut PeerSession,
    task_id: u32,
    ts: u64,
    prepared: &PreparedPayload,
) {
    match prepared {
        PreparedPayload::Single { flags, body } => {
            let Some(seq) = peer.next_send_seq() else {
                warn!(peer = %peer.peer_addr, "AEAD sequence space exhausted; re-handshake required");
                return;
            };
            let header = PacketHeader::new(*flags, task_id, seq, ts, my_node_id);
            let plain = GuardedPacket::new(header.to_bytes().to_vec(), body.clone());
            match plain.encrypt(&peer.send_cipher, seq) {
                Ok(encrypted) => {
                    let _ = wire_tx
                        .send(WireFrame::EncryptedData {
                            peer_addr: peer.peer_addr.clone(),
                            packet: encrypted,
                            count_message: true,
                        })
                        .await;
                }
                Err(err) => warn!(%err, "failed encrypting SemanticPacket"),
            }
        }
        PreparedPayload::Fragmented { flags, encoded } => {
            let msg_id = peer.msg_id_counter;
            peer.msg_id_counter = peer.msg_id_counter.wrapping_add(1);
            let frags = match split_payload_into_fragments(msg_id, encoded, max_fragment_payload) {
                Ok(f) => f,
                Err(err) => {
                    warn!(%err, "failed fragmenting large SemanticPayload");
                    return;
                }
            };

            let last_idx = frags.len().saturating_sub(1);
            for (idx, frag_chunk) in frags.into_iter().enumerate() {
                let Some(seq) = peer.next_send_seq() else {
                    warn!(peer = %peer.peer_addr, "AEAD sequence space exhausted during fragmentation");
                    return;
                };
                let header = PacketHeader::new(*flags, task_id, seq, ts, my_node_id);
                let plain = GuardedPacket::new(header.to_bytes().to_vec(), frag_chunk);
                match plain.encrypt(&peer.send_cipher, seq) {
                    Ok(encrypted) => {
                        if wire_tx
                            .send(WireFrame::EncryptedData {
                                peer_addr: peer.peer_addr.clone(),
                                packet: encrypted,
                                count_message: idx == last_idx,
                            })
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    Err(err) => {
                        warn!(%err, "failed encrypting fragment");
                        return;
                    }
                }
            }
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
