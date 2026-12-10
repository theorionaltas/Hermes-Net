use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use hermes_net::core::{
    expand_prefix_fp16_to_fp32, expand_prefix_fp32, truncate_prefix_fp16, truncate_prefix_fp32,
    DeliveryPolicy, FecConfig, HermesPort, HermesPortConfig, OutboundQueuePolicy, PacketHeader,
    RecommendedQuantize, SemanticGate, SemanticGateConfig, SemanticPayload, SendOptions,
    DTYPE_FP16_PREFIX, DTYPE_FP32, DTYPE_FP32_PREFIX, FLAG_FEC_PARITY, FLAG_TELEMETRY,
};
use hermes_net::transport::{LossyConfig, LossyTransport, Transport, TransportResult, UdpTransport};

/// Fault-injecting transport that drops specific outbound `FLAG_FRAGMENTED` packet indices
/// (e.g., fragments `0`, `1`, and the final tail) while letting all other frames & FEC parity pass.
struct SelectiveFragmentDropTransport {
    inner: UdpTransport,
    frag_counter: AtomicUsize,
    drop_indices: Vec<usize>,
}

#[async_trait]
impl Transport for SelectiveFragmentDropTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        if let Ok(hdr) = PacketHeader::from_bytes(&data) {
            if hdr.is_fragmented() {
                let idx = self.frag_counter.fetch_add(1, Ordering::Relaxed);
                if self.drop_indices.contains(&idx) {
                    return Ok(());
                }
            }
        }
        self.inner.send_packet(peer_addr, data).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        self.inner.recv_packet().await
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }
}

/// Transport with slow outbound sends to reliably exercise pre-encryption freshness scheduling.
struct SlowOutboundTransport {
    inner: UdpTransport,
    send_delay: Duration,
}

#[async_trait]
impl Transport for SlowOutboundTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        if let Ok(hdr) = PacketHeader::from_bytes(&data) {
            if !hdr.is_handshake() && !hdr.is_telemetry() {
                tokio::time::sleep(self.send_delay).await;
            }
        }
        self.inner.send_packet(peer_addr, data).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        self.inner.recv_packet().await
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }
}

#[tokio::test]
async fn prefix_uep_fec_recovers_dropped_leading_fragments_zero_rtt() {
    let mut receiver = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind rx"),
        HermesPortConfig::new(801)
            .with_delivery_policy(DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.5,
                assembly_timeout: Duration::from_millis(80),
            })
            .with_telemetry_interval(None),
    )
    .expect("spawn rx");
    let rx_addr = receiver.local_addr().to_string();

    // 8 x 128 FP32 = 4096 B tensor; at max_fragment_payload=512 (chunk=496B) -> 9 fragments total.
    // Drop leading fragments 0 and 1 AND final tail fragment 8!
    let tx_transport = SelectiveFragmentDropTransport {
        inner: UdpTransport::bind("127.0.0.1:0").await.expect("bind tx"),
        frag_counter: AtomicUsize::new(0),
        drop_indices: vec![0, 1, 8],
    };
    let sender = HermesPort::spawn(
        tx_transport,
        HermesPortConfig::new(801)
            .with_peer_addr(rx_addr)
            .with_max_fragment_payload(512)
            .with_fec(Some(FecConfig::new(0.5, 0.5)))
            .with_telemetry_interval(None),
    )
    .expect("spawn tx");

    sender.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    receiver.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    let raw_tensor: Vec<u8> = (1..=1024u32)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    sender
        .send_latent([8, 128, 0, 0], DTYPE_FP32, Bytes::from(raw_tensor.clone()))
        .await
        .expect("send fragmented with FEC");

    let pkt = receiver
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv FEC-recovered partial packet");

    let stats = receiver.stats();
    assert_eq!(stats.fec_fragments_recovered, 2);
    assert_eq!(stats.partial_packets_delivered, 1);
    assert_eq!(stats.packets_dropped_crypto, 0);

    let SemanticPayload::LatentTensor {
        dims,
        dtype,
        raw_bytes,
    } = pkt.payload
    else {
        panic!("expected LatentTensor");
    };
    assert_eq!(dims, [8, 128, 0, 0]);
    assert_eq!(dtype, DTYPE_FP32);
    assert_eq!(raw_bytes.len(), raw_tensor.len());
    // Leading 2048 bytes (including fragments 0 and 1 that were dropped!) recovered bit-for-bit!
    assert_eq!(&raw_bytes[..2048], &raw_tensor[..2048]);
}

#[tokio::test]
async fn freshness_latest_per_task_supersedes_stale_updates_while_preserving_critical() {
    let mut receiver = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind rx"),
        HermesPortConfig::new(802).with_telemetry_interval(None),
    )
    .expect("spawn rx");
    let rx_addr = receiver.local_addr().to_string();

    let slow_tx = SlowOutboundTransport {
        inner: UdpTransport::bind("127.0.0.1:0").await.expect("bind tx"),
        send_delay: Duration::from_millis(20),
    };
    let sender = HermesPort::spawn(
        slow_tx,
        HermesPortConfig::new(802)
            .with_peer_addr(rx_addr)
            .with_queue_policy(OutboundQueuePolicy::FreshnessLatestPerTask)
            .with_telemetry_interval(None),
    )
    .expect("spawn tx");

    sender.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    receiver.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    // Rapidly enqueue 25 non-critical state updates + 2 critical control frames.
    for step in 0..25u32 {
        sender.send_tokens(vec![step]).await.expect("send state");
        if step == 5 {
            sender
                .send_tokens_with_options(vec![999_001], SendOptions::new().with_critical(true))
                .await
                .expect("send crit 1");
        }
        if step == 15 {
            sender
                .send_tokens_with_options(vec![999_002], SendOptions::new().with_critical(true))
                .await
                .expect("send crit 2");
        }
    }

    let mut received = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        match receiver.recv_timeout(Duration::from_millis(120)).await {
            Ok(pkt) => {
                if let SemanticPayload::DiscreteTokens(toks) = pkt.payload {
                    received.push(toks[0]);
                    if toks[0] == 24 && received.contains(&999_001) && received.contains(&999_002) {
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }

    let tx_stats = sender.stats();
    let rx_stats = receiver.stats();
    assert!(
        tx_stats.packets_superseded_stale >= 10,
        "expected stale updates to be superseded before encryption, got {}",
        tx_stats.packets_superseded_stale
    );
    assert!(received.contains(&999_001), "critical frame 1 missing: {received:?}");
    assert!(received.contains(&999_002), "critical frame 2 missing: {received:?}");
    assert_eq!(
        received.iter().copied().filter(|&v| v < 100).max(),
        Some(24),
        "freshest state 24 must arrive: {received:?}"
    );
    assert_eq!(rx_stats.packets_dropped_replay, 0);
    assert_eq!(rx_stats.packets_dropped_crypto, 0);
}

#[tokio::test]
async fn encrypted_telemetry_measures_rtt_and_loss_and_emits_link_advice() {
    let rx_lossy = LossyTransport::new(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind rx"),
        LossyConfig {
            drop_rate: 0.0,
            delay: Duration::from_millis(20),
        },
    );
    let receiver = HermesPort::spawn(
        rx_lossy,
        HermesPortConfig::new(803).with_telemetry_interval(Some(Duration::from_millis(40))),
    )
    .expect("spawn rx");
    let rx_addr = receiver.local_addr().to_string();

    // 18% loss + 20ms one-way delay (40ms RTT) on outbound A -> B link.
    let tx_lossy = LossyTransport::new(
        UdpTransport::bind("127.0.0.1:0").await.expect("bind tx"),
        LossyConfig {
            drop_rate: 0.18,
            delay: Duration::from_millis(20),
        },
    );
    let sender = HermesPort::spawn(
        tx_lossy,
        HermesPortConfig::new(803)
            .with_peer_addr(rx_addr)
            .with_telemetry_interval(Some(Duration::from_millis(40))),
    )
    .expect("spawn tx");

    sender.wait_ready(Duration::from_secs(3)).await.expect("tx ready");
    receiver.wait_ready(Duration::from_secs(3)).await.expect("rx ready");

    // Generate data traffic so receiver observes realistic sequence loss on A -> B.
    for i in 0..45u32 {
        sender.send_tokens(vec![i]).await.expect("send");
        tokio::time::sleep(Duration::from_millis(6)).await;
    }

    // Wait briefly for telemetry echo round-trips to settle.
    tokio::time::sleep(Duration::from_millis(180)).await;

    let metrics = sender.link_metrics();
    assert_eq!(metrics.len(), 1);
    let m = metrics[0];
    assert!(m.samples >= 1, "expected at least 1 telemetry echo sample");
    assert!(m.srtt_ms >= 30.0, "expected RTT >= 30ms, got {}ms", m.srtt_ms);
    assert!(m.loss_rate > 0.02, "expected non-trivial loss_rate, got {}", m.loss_rate);

    let advice = sender.link_advice();
    assert_eq!(advice.len(), 1);
    assert!(
        matches!(
            advice[0].quantize,
            RecommendedQuantize::Fp16 | RecommendedQuantize::QInt8
        ),
        "expected ABR downgrade under lossy/40ms link, got {:?}",
        advice[0]
    );
    assert!(advice[0].fec_parity_ratio >= 0.25);
    assert!(receiver.stats().packets_received > 0);
}

#[tokio::test]
async fn forged_telemetry_and_fec_frames_silently_dropped() {
    let mut receiver = HermesPort::bind_udp("127.0.0.1:0", 804, None)
        .await
        .expect("bind rx");
    let rx_addr = receiver.local_addr().to_string();

    let sender = HermesPort::bind_udp("127.0.0.1:0", 804, Some(rx_addr.clone()))
        .await
        .expect("bind tx");
    sender.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    receiver.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    // Attacker spoofs sender's node_id with forged FLAG_TELEMETRY and FLAG_FEC_PARITY frames.
    let attacker = UdpTransport::bind("127.0.0.1:0").await.expect("attacker");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;

    for &flag in &[FLAG_TELEMETRY, FLAG_FEC_PARITY] {
        let fake_hdr = PacketHeader::new(flag, 804, 9999, now, sender.node_id());
        let mut forged = fake_hdr.to_bytes().to_vec();
        forged.extend_from_slice(&[0xDE; 12 + 16 + 24]);
        attacker
            .send_packet(&rx_addr, Bytes::from(forged))
            .await
            .expect("inject forged");
    }

    // Legitimate packet must still arrive cleanly right after the forgery attempt.
    sender.send_tokens(vec![42, 43]).await.expect("send valid");
    let pkt = receiver
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv valid");
    assert_eq!(pkt.payload, SemanticPayload::DiscreteTokens(vec![42, 43]));

    let stats = receiver.stats();
    assert!(
        stats.packets_dropped_crypto >= 2,
        "expected forged telemetry & FEC frames dropped by AEAD, got {}",
        stats.packets_dropped_crypto
    );
}

#[tokio::test]
async fn prefix_truncation_fp32_and_fp16_udp_roundtrip() {
    let mut receiver = HermesPort::bind_udp("127.0.0.1:0", 805, None)
        .await
        .expect("bind rx");
    let sender = HermesPort::bind_udp(
        "127.0.0.1:0",
        805,
        Some(receiver.local_addr().to_string()),
    )
    .await
    .expect("bind tx");

    sender.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    receiver.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    let vals: Vec<f32> = (1..=128).map(|i| (i as f32) * 0.125).collect();
    let raw_fp32: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    // 1. FP32 prefix (50%)
    let p32 = truncate_prefix_fp32(&raw_fp32, 0.5).expect("trunc fp32");
    assert_eq!(p32.len(), 64 * 4);
    sender
        .send_latent([1, 128, 0, 0], DTYPE_FP32_PREFIX, p32)
        .await
        .expect("send fp32 prefix");
    let pkt1 = receiver.recv_timeout(Duration::from_secs(2)).await.expect("rx 1");
    let SemanticPayload::LatentTensor {
        dtype, raw_bytes, ..
    } = pkt1.payload
    else {
        panic!("expected LatentTensor");
    };
    assert_eq!(dtype, DTYPE_FP32_PREFIX);
    let expanded32 = expand_prefix_fp32(&raw_bytes, 128).expect("expand32");
    assert_eq!(&expanded32[..64 * 4], &raw_fp32[..64 * 4]);
    assert!(expanded32[64 * 4..].iter().all(|&b| b == 0));

    // 2. FP16 prefix (25%)
    let p16 = truncate_prefix_fp16(&raw_fp32, 0.25).expect("trunc fp16");
    assert_eq!(p16.len(), 32 * 2);
    sender
        .send_latent([1, 128, 0, 0], DTYPE_FP16_PREFIX, p16)
        .await
        .expect("send fp16 prefix");
    let pkt2 = receiver.recv_timeout(Duration::from_secs(2)).await.expect("rx 2");
    let SemanticPayload::LatentTensor {
        dtype, raw_bytes, ..
    } = pkt2.payload
    else {
        panic!("expected LatentTensor");
    };
    assert_eq!(dtype, DTYPE_FP16_PREFIX);
    let expanded16 = expand_prefix_fp16_to_fp32(&raw_bytes, 128).expect("expand16");
    assert_eq!(expanded16.len(), 128 * 4);
    assert!(expanded16[32 * 4..].iter().all(|&b| b == 0));
}

#[tokio::test]
async fn semantic_gate_suppresses_redundant_embeddings_over_live_udp() {
    let mut receiver = HermesPort::bind_udp("127.0.0.1:0", 806, None)
        .await
        .expect("bind rx");
    let sender = HermesPort::bind_udp(
        "127.0.0.1:0",
        806,
        Some(receiver.local_addr().to_string()),
    )
    .await
    .expect("bind tx");

    sender.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    receiver.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    let mut gate = SemanticGate::new(
        SemanticGateConfig::with_budget(16_000.0)
            .with_min_aois_threshold(0.05)
            .with_max_silence(Duration::from_secs(5)),
    );
    let t0 = Instant::now();
    let mut sent_count = 0usize;

    // 40 steps: mostly steady state with 3 sharp semantic regime switches at steps 10, 20, 30.
    for step in 0..40usize {
        let regime = step / 10;
        let mut emb = vec![0.01f32; 64];
        emb[regime * 10] = 1.0;
        emb[regime * 10 + 1] = 0.5 + (step % 10) as f32 * 0.002;

        let dec = gate.evaluate_at(&emb, 256, t0 + Duration::from_millis(step as u64 * 20));
        if dec.should_send {
            let bytes: Vec<u8> = emb.iter().flat_map(|v| v.to_le_bytes()).collect();
            sender
                .send_latent([1, 64, 0, 0], DTYPE_FP32, Bytes::from(bytes))
                .await
                .expect("send gated");
            sent_count += 1;
        }
    }

    assert!(
        (4..=10).contains(&sent_count),
        "expected sharp >75% suppression while delivering all 4 regimes, sent {sent_count}/40"
    );

    for _ in 0..sent_count {
        let pkt = receiver
            .recv_timeout(Duration::from_secs(2))
            .await
            .expect("recv gated");
        assert!(matches!(pkt.payload, SemanticPayload::LatentTensor { .. }));
    }
}

/// Adversarial transport whose `recv_packet` is ALWAYS ready (delivering real UDP packets when
/// available, otherwise immediately yielding malformed flood datagrams to test anti-starvation).
struct ContinuousFloodTransport {
    inner: UdpTransport,
}

#[async_trait]
impl Transport for ContinuousFloodTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        self.inner.send_packet(peer_addr, data).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        tokio::select! {
            biased;
            real = self.inner.recv_packet() => real,
            _ = tokio::task::yield_now() => {
                Ok(("127.0.0.1:9999".to_string(), Bytes::from_static(b"UDP_FLOOD_GARBAGE")))
            }
        }
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }
}

#[tokio::test]
async fn inbound_udp_flood_does_not_starve_outbound_sends_or_handshakes() {
    let mut peer_b = HermesPort::bind_udp("127.0.0.1:0", 807, None)
        .await
        .expect("bind b");
    let b_addr = peer_b.local_addr().to_string();

    let flooded_transport = ContinuousFloodTransport {
        inner: UdpTransport::bind("127.0.0.1:0").await.expect("bind a"),
    };
    let peer_a = HermesPort::spawn(
        flooded_transport,
        HermesPortConfig::new(807)
            .with_peer_addr(b_addr)
            .with_telemetry_interval(Some(Duration::from_millis(40))),
    )
    .expect("spawn flooded a");

    // Under a biased select, ContinuousFloodTransport would starve retry_tick and cmd_rx forever.
    peer_a.wait_ready(Duration::from_secs(2)).await.expect("a ready under flood");
    peer_b.wait_ready(Duration::from_secs(2)).await.expect("b ready under flood");

    for i in 0..20u32 {
        peer_a.send_tokens(vec![i]).await.expect("send under flood");
    }
    for i in 0..20u32 {
        let pkt = peer_b
            .recv_timeout(Duration::from_secs(2))
            .await
            .expect("recv under flood");
        assert_eq!(pkt.payload, SemanticPayload::DiscreteTokens(vec![i]));
    }

    let stats_a = peer_a.stats();
    assert!(
        stats_a.packets_dropped_malformed > 0,
        "expected continuous flood datagrams to be silently dropped"
    );
    assert_eq!(stats_a.packets_sent, 20);
}
