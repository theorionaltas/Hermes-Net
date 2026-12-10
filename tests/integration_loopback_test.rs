//! End-to-end UDP loopback, adversarial tamper/replay, lossy-WAN, and hot-reconnect tests.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use hermes_net::core::{
    HermesPort, HermesPortConfig, SemanticPayload, DTYPE_FP32,
};
use hermes_net::transport::{LossyConfig, LossyTransport, Transport, TransportResult, UdpTransport};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn make_fp32_tensor(len: usize, seed: f32) -> Bytes {
    let bytes: Vec<u8> = (0..len)
        .flat_map(|i| (seed + (i as f32) * 0.125).to_le_bytes())
        .collect();
    Bytes::from(bytes)
}

#[tokio::test]
async fn udp_loopback_authenticated_handshake_and_bidirectional_tensors() {
    let mut bob = HermesPort::bind_udp("127.0.0.1:0", 101, None)
        .await
        .expect("bind bob");
    let bob_addr = bob.local_addr().to_string();

    let mut alice = HermesPort::bind_udp("127.0.0.1:0", 101, Some(bob_addr))
        .await
        .expect("bind alice");

    alice
        .wait_ready(Duration::from_secs(2))
        .await
        .expect("alice ready");
    bob.wait_ready(Duration::from_secs(2))
        .await
        .expect("bob ready");

    // 1. Alice -> Bob: 1x128 FP32 LatentTensor + measure loopback RTT
    let tensor_a = make_fp32_tensor(128, 1.0);
    let tensor_b = make_fp32_tensor(128, -2.5);

    let start = Instant::now();
    alice
        .send_latent([1, 128, 1, 1], DTYPE_FP32, tensor_a.clone())
        .await
        .expect("alice send_latent");

    let pkt_at_bob = bob
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("bob recv");
    assert_eq!(pkt_at_bob.header.source_node, alice.node_id());
    assert_eq!(pkt_at_bob.header.task_id, 101);
    assert_eq!(
        pkt_at_bob.payload,
        SemanticPayload::LatentTensor {
            dims: [1, 128, 1, 1],
            dtype: DTYPE_FP32,
            raw_bytes: tensor_a,
        }
    );

    // 2. Bob -> Alice reply
    bob.send_latent([1, 128, 1, 1], DTYPE_FP32, tensor_b.clone())
        .await
        .expect("bob send_latent");

    let pkt_at_alice = alice
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("alice recv");
    let rtt = start.elapsed();
    assert_eq!(pkt_at_alice.header.source_node, bob.node_id());
    assert_eq!(
        pkt_at_alice.payload,
        SemanticPayload::LatentTensor {
            dims: [1, 128, 1, 1],
            dtype: DTYPE_FP32,
            raw_bytes: tensor_b,
        }
    );
    assert!(
        rtt < Duration::from_millis(50),
        "unexpectedly high loopback RTT: {rtt:?}"
    );

    // 3. DiscreteTokens & RawBytes
    alice
        .send_tokens(vec![7, 42, 1024])
        .await
        .expect("send tokens");
    let tok_pkt = bob
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv tokens");
    assert_eq!(tok_pkt.payload, SemanticPayload::DiscreteTokens(vec![7, 42, 1024]));

    bob.send_raw(Bytes::from_static(b"control-ack"))
        .await
        .expect("send raw");
    let raw_pkt = alice
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv raw");
    assert_eq!(
        raw_pkt.payload,
        SemanticPayload::RawBytes(Bytes::from_static(b"control-ack"))
    );
}

#[tokio::test]
async fn concurrent_p2p_dial_without_deadlock() {
    let t_a = UdpTransport::bind("127.0.0.1:0").await.expect("bind a");
    let t_b = UdpTransport::bind("127.0.0.1:0").await.expect("bind b");
    let addr_a = t_a.local_addr().expect("addr a");
    let addr_b = t_b.local_addr().expect("addr b");

    // Both nodes dial each other concurrently at startup
    let mut node_a = HermesPort::spawn(t_a, HermesPortConfig::new(202).with_peer_addr(addr_b))
        .expect("spawn a");
    let mut node_b = HermesPort::spawn(t_b, HermesPortConfig::new(202).with_peer_addr(addr_a))
        .expect("spawn b");

    // Queue packets immediately even before handshake settles
    node_a
        .send_tokens(vec![1, 2, 3])
        .await
        .expect("a send");
    node_b
        .send_tokens(vec![4, 5, 6])
        .await
        .expect("b send");

    let rx_b = node_b
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("b recv");
    let rx_a = node_a
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("a recv");

    assert_eq!(rx_b.payload, SemanticPayload::DiscreteTokens(vec![1, 2, 3]));
    assert_eq!(rx_a.payload, SemanticPayload::DiscreteTokens(vec![4, 5, 6]));
}

/// Wire-tapping transport wrapper used in adversarial tests to capture real ciphertext frames.
struct SniffingTransport {
    inner: UdpTransport,
    captured: Arc<Mutex<Vec<Bytes>>>,
}

#[async_trait]
impl Transport for SniffingTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        self.captured.lock().unwrap().push(data.clone());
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
async fn adversarial_tamper_and_replay_100_percent_silently_dropped() {
    let mut bob = HermesPort::bind_udp("127.0.0.1:0", 303, None)
        .await
        .expect("bind bob");
    let bob_addr = bob.local_addr().to_string();

    let captured = Arc::new(Mutex::new(Vec::<Bytes>::new()));
    let alice_udp = UdpTransport::bind("127.0.0.1:0").await.expect("bind alice");
    let alice_sniffer = SniffingTransport {
        inner: alice_udp,
        captured: Arc::clone(&captured),
    };
    let alice = HermesPort::spawn(
        alice_sniffer,
        HermesPortConfig::new(303).with_peer_addr(bob_addr.clone()),
    )
    .expect("spawn alice");

    alice
        .wait_ready(Duration::from_secs(2))
        .await
        .expect("alice ready");
    bob.wait_ready(Duration::from_secs(2))
        .await
        .expect("bob ready");

    // Send 10 legitimate encrypted packets
    for i in 0..10u32 {
        alice.send_tokens(vec![i]).await.expect("send valid");
    }
    for i in 0..10u32 {
        let pkt = bob
            .recv_timeout(Duration::from_secs(2))
            .await
            .expect("recv valid");
        assert_eq!(pkt.payload, SemanticPayload::DiscreteTokens(vec![i]));
    }

    // Grab captured encrypted data frames (filter out handshake bit 2 and telemetry bit 5)
    let data_frames: Vec<Bytes> = captured
        .lock()
        .unwrap()
        .iter()
        .filter(|f| f.len() >= 84 && (f[3] & ((1 << 2) | (1 << 5))) == 0)
        .cloned()
        .collect();
    assert_eq!(data_frames.len(), 10);

    // Independent attacker UDP socket injects replays, tampered frames, and malformed garbage
    let attacker = UdpTransport::bind("127.0.0.1:0")
        .await
        .expect("bind attacker");
    let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF);

    // 1. Replay all 10 valid frames 3 times each (30 replays)
    for _ in 0..3 {
        for frame in &data_frames {
            attacker
                .send_packet(&bob_addr, frame.clone())
                .await
                .expect("replay inject");
        }
    }

    // 2. Mutate single bytes in ciphertext/tag/nonce/header across 30 frames (30 tampered)
    for i in 0..30 {
        let mut bad = data_frames[i % data_frames.len()].to_vec();
        let pos = rng.gen_range(56..bad.len()); // nonce, tag, or ciphertext
        bad[pos] ^= 0x01;
        attacker
            .send_packet(&bob_addr, Bytes::from(bad))
            .await
            .expect("tamper inject");
    }

    // 3. Inject 10 short / wrong-magic garbage packets
    for _ in 0..10 {
        attacker
            .send_packet(&bob_addr, Bytes::from_static(b"not-a-hermes-packet"))
            .await
            .expect("garbage inject");
    }

    // Send one final legitimate sentinel packet from Alice to flush processing order
    alice
        .send_tokens(vec![999_999])
        .await
        .expect("send sentinel");

    // Bob MUST receive ONLY the sentinel — zero replayed or tampered packets leak upward!
    let sentinel = bob
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv sentinel");
    assert_eq!(sentinel.payload, SemanticPayload::DiscreteTokens(vec![999_999]));

    let stats = bob.stats();
    assert_eq!(stats.packets_received, 11);
    assert!(
        stats.packets_dropped_replay >= 30,
        "expected >=30 replayed drops, got {:?}",
        stats
    );
    assert!(
        stats.packets_dropped_crypto + stats.packets_dropped_replay >= 60,
        "expected >=60 crypto+replay drops, got {:?}",
        stats
    );
    assert!(
        stats.packets_dropped_malformed >= 10,
        "expected >=10 malformed drops, got {:?}",
        stats
    );
}

#[tokio::test]
async fn hot_pluggable_reconnect_on_peer_restart() {
    let mut server = HermesPort::bind_udp("127.0.0.1:0", 404, None)
        .await
        .expect("bind server");
    let server_addr = server.local_addr().to_string();

    // First client connects and sends a packet
    {
        let client_v1 = HermesPort::bind_udp("127.0.0.1:0", 404, Some(server_addr.clone()))
            .await
            .expect("bind client_v1");
        client_v1
            .wait_ready(Duration::from_secs(2))
            .await
            .expect("v1 ready");
        client_v1
            .send_raw(Bytes::from_static(b"session-one"))
            .await
            .expect("send v1");

        let p1 = server
            .recv_timeout(Duration::from_secs(2))
            .await
            .expect("recv v1");
        assert_eq!(p1.payload, SemanticPayload::RawBytes(Bytes::from_static(b"session-one")));
    }

    // Second client (simulating edge node restart with fresh identity & ephemeral keys) connects
    let client_v2 = HermesPort::bind_udp("127.0.0.1:0", 404, Some(server_addr))
        .await
        .expect("bind client_v2");
    client_v2
        .wait_ready(Duration::from_secs(2))
        .await
        .expect("v2 ready");
    client_v2
        .send_raw(Bytes::from_static(b"session-two"))
        .await
        .expect("send v2");

    let p2 = server
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv v2");
    assert_eq!(p2.payload, SemanticPayload::RawBytes(Bytes::from_static(b"session-two")));
    assert!(server.stats().handshakes_completed >= 2);
}

#[tokio::test]
async fn lossy_udp_transport_completes_handshake_and_delivers() {
    let udp_a = UdpTransport::bind("127.0.0.1:0").await.expect("bind a");
    let udp_b = UdpTransport::bind("127.0.0.1:0").await.expect("bind b");
    let addr_b = udp_b.local_addr().expect("addr b");

    let lossy_a = LossyTransport::new(
        udp_a,
        LossyConfig {
            drop_rate: 0.25,
            delay: Duration::from_millis(1),
        },
    );
    let lossy_b = LossyTransport::new(
        udp_b,
        LossyConfig {
            drop_rate: 0.25,
            delay: Duration::from_millis(1),
        },
    );

    let mut node_b = HermesPort::spawn(lossy_b, HermesPortConfig::new(505)).expect("spawn b");
    let node_a = HermesPort::spawn(lossy_a, HermesPortConfig::new(505).with_peer_addr(addr_b))
        .expect("spawn a");

    node_a
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("lossy handshake a ready");
    node_b
        .wait_ready(Duration::from_secs(3))
        .await
        .expect("lossy handshake b ready");

    // Send 20 packets under 25% loss; verify multiple authenticated packets arrive intact
    for seq in 0..20u32 {
        node_a.send_tokens(vec![seq]).await.expect("send");
    }

    let mut received = 0usize;
    while let Ok(pkt) = node_b.recv_timeout(Duration::from_millis(150)).await {
        if let SemanticPayload::DiscreteTokens(toks) = pkt.payload {
            assert_eq!(toks.len(), 1);
            received += 1;
        }
    }
    assert!(
        received >= 5,
        "expected multiple packets to survive 25% loss, got {received}"
    );
}
