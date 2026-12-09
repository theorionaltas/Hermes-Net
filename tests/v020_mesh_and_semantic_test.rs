//! v0.2.0 end-to-end tests: multi-agent mesh, task-domain Pub/Sub, 128KB UDP fragmentation,
//! LZ4 compression, FP16/QINT8 quantization, and ISFR-inspired prefix-partial delivery.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use hermes_net::core::{
    dequantize_fp16_to_fp32, dequantize_qint8_to_fp32, quantize_fp32_to_fp16,
    quantize_fp32_to_qint8, DeliveryPolicy, HermesPort, HermesPortConfig, SemanticPayload,
    SendOptions, DTYPE_FP16, DTYPE_FP32, DTYPE_QINT8_SYM,
};
use hermes_net::transport::{Transport, TransportResult, UdpTransport};

#[tokio::test]
async fn three_agent_mesh_broadcast_unicast_and_task_pubsub() {
    let mut worker_a = HermesPort::bind_udp("127.0.0.1:0", 101, None)
        .await
        .expect("bind worker_a");
    let mut worker_b = HermesPort::bind_udp("127.0.0.1:0", 101, None)
        .await
        .expect("bind worker_b");

    let addr_a = worker_a.local_addr().to_string();
    let addr_b = worker_b.local_addr().to_string();

    let coordinator = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0")
            .await
            .expect("bind coord"),
        HermesPortConfig::new(101).with_peer_addrs([addr_a, addr_b]),
    )
    .expect("spawn coordinator");

    coordinator
        .wait_peers(2, Duration::from_secs(2))
        .await
        .expect("coord 2 peers");
    worker_a
        .wait_ready(Duration::from_secs(2))
        .await
        .expect("a ready");
    worker_b
        .wait_ready(Duration::from_secs(2))
        .await
        .expect("b ready");

    assert_eq!(coordinator.peers().len(), 2);
    assert_eq!(coordinator.stats().active_peers, 2);

    // 1. Broadcast to both workers
    let shared_vec = Bytes::from(vec![0x3Fu8; 256]);
    coordinator
        .send_latent([1, 64, 0, 0], DTYPE_FP32, shared_vec.clone())
        .await
        .expect("broadcast");

    let pkt_a = worker_a
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("a recv broadcast");
    let pkt_b = worker_b
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("b recv broadcast");
    assert_eq!(pkt_a.header.source_node, coordinator.node_id());
    assert_eq!(pkt_b.header.source_node, coordinator.node_id());
    assert_eq!(pkt_a.payload, pkt_b.payload);

    // 2. Targeted unicast to worker_a only
    coordinator
        .send_tokens_to(worker_a.node_id(), vec![111, 222], SendOptions::default())
        .await
        .expect("unicast a");

    let uni_a = worker_a
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("a recv unicast");
    assert_eq!(uni_a.payload, SemanticPayload::DiscreteTokens(vec![111, 222]));
    assert!(
        worker_b
            .recv_timeout(Duration::from_millis(80))
            .await
            .is_err(),
        "worker_b should not receive unicast addressed to worker_a"
    );

    // 3. Task-Domain Semantic Pub/Sub: only worker_a subscribes to task 777
    worker_a.subscribe_task(777).await.expect("sub 777");
    tokio::time::sleep(Duration::from_millis(20)).await;

    coordinator
        .send_tokens_with_options(
            vec![7, 7, 7],
            SendOptions {
                task_id: Some(777),
                ..Default::default()
            },
        )
        .await
        .expect("pub task 777");

    let pub_a = worker_a
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("a recv task 777");
    assert_eq!(pub_a.header.task_id, 777);
    assert_eq!(pub_a.payload, SemanticPayload::DiscreteTokens(vec![7, 7, 7]));

    assert!(
        worker_b
            .recv_timeout(Duration::from_millis(80))
            .await
            .is_err(),
        "worker_b should silently filter unsubscribed task_id=777"
    );
}

#[tokio::test]
async fn large_tensor_128kb_udp_fragmentation_and_reassembly() {
    let mut rx = HermesPort::bind_udp("127.0.0.1:0", 202, None)
        .await
        .expect("bind rx");
    let rx_addr = rx.local_addr().to_string();

    let tx = HermesPort::bind_udp("127.0.0.1:0", 202, Some(rx_addr))
        .await
        .expect("bind tx");

    tx.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    rx.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    // 128 KB FP32 tensor (32,768 floats -> ~110 MTU-safe encrypted UDP fragments!)
    let large_bytes: Vec<u8> = (0..32_768u32)
        .flat_map(|i| ((i as f32) * 0.001).to_le_bytes())
        .collect();
    let expected = Bytes::from(large_bytes);

    tx.send_latent([1, 128, 256, 1], DTYPE_FP32, expected.clone())
        .await
        .expect("send 128KB");

    let pkt = rx
        .recv_timeout(Duration::from_secs(3))
        .await
        .expect("recv 128KB");
    assert_eq!(
        pkt.payload,
        SemanticPayload::LatentTensor {
            dims: [1, 128, 256, 1],
            dtype: DTYPE_FP32,
            raw_bytes: expected,
        }
    );
}

#[tokio::test]
async fn lz4_compression_and_fp16_qint8_quantized_udp_roundtrip() {
    let mut rx = HermesPort::bind_udp("127.0.0.1:0", 303, None)
        .await
        .expect("bind rx");
    let rx_addr = rx.local_addr().to_string();
    let tx = HermesPort::bind_udp("127.0.0.1:0", 303, Some(rx_addr))
        .await
        .expect("bind tx");
    tx.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    rx.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    // 1. Sparse 16KB tensor with LZ4 compression shrinks into a single UDP frame
    let sparse = Bytes::from(vec![0u8; 16_384]);
    tx.send_latent_with_options(
        [1, 4096, 0, 0],
        DTYPE_FP32,
        sparse.clone(),
        SendOptions {
            compress: true,
            ..Default::default()
        },
    )
    .await
    .expect("send compressed");
    let pkt_sparse = rx
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv compressed");
    assert_eq!(
        pkt_sparse.payload,
        SemanticPayload::LatentTensor {
            dims: [1, 4096, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: sparse,
        }
    );

    // 2. FP16 and QINT8 quantized 1x128 embeddings over UDP
    let vals: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.025).collect();
    let fp32_raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let fp16_bytes = quantize_fp32_to_fp16(&fp32_raw).expect("fp16");
    tx.send_latent([1, 128, 0, 0], DTYPE_FP16, fp16_bytes)
        .await
        .expect("send fp16");
    let pkt_fp16 = rx
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv fp16");
    if let SemanticPayload::LatentTensor {
        dtype, raw_bytes, ..
    } = pkt_fp16.payload
    {
        assert_eq!(dtype, DTYPE_FP16);
        let decoded = dequantize_fp16_to_fp32(&raw_bytes).expect("dequant fp16");
        for (orig, c) in vals.iter().zip(decoded.as_chunks::<4>().0) {
            assert!((orig - f32::from_le_bytes(*c)).abs() < 2e-3);
        }
    } else {
        panic!("expected FP16 LatentTensor");
    }

    let q8_bytes = quantize_fp32_to_qint8(&fp32_raw).expect("qint8");
    tx.send_latent([1, 128, 0, 0], DTYPE_QINT8_SYM, q8_bytes)
        .await
        .expect("send qint8");
    let pkt_q8 = rx
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("recv qint8");
    if let SemanticPayload::LatentTensor {
        dtype, raw_bytes, ..
    } = pkt_q8.payload
    {
        assert_eq!(dtype, DTYPE_QINT8_SYM);
        let decoded = dequantize_qint8_to_fp32(&raw_bytes).expect("dequant qint8");
        for (orig, c) in vals.iter().zip(decoded.as_chunks::<4>().0) {
            assert!((orig - f32::from_le_bytes(*c)).abs() < 0.03);
        }
    } else {
        panic!("expected QINT8 LatentTensor");
    }
}

/// Deterministic transport wrapper that forwards handshake frames and the first `keep_data_frags`
/// data frames, then drops trailing data frames (simulating harsh WAN tail loss for ISFR testing).
struct TailDroppingTransport {
    inner: UdpTransport,
    keep_data_frags: usize,
    data_sent: Arc<AtomicUsize>,
}

#[async_trait]
impl Transport for TailDroppingTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        // Handshake frames (flags bit 2 == 1) always pass through
        let is_handshake = data.len() >= 4 && (data[3] & (1 << 2)) != 0;
        if !is_handshake {
            let idx = self.data_sent.fetch_add(1, Ordering::SeqCst);
            if idx >= self.keep_data_frags {
                return Ok(()); // Drop trailing fragment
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
async fn isfr_prefix_partial_delivery_over_tail_dropping_udp() {
    let rx_udp = UdpTransport::bind("127.0.0.1:0").await.expect("bind rx");
    let rx_addr = rx_udp.local_addr().expect("rx addr");
    let mut rx = HermesPort::spawn(
        rx_udp,
        HermesPortConfig::new(404).with_delivery_policy(DeliveryPolicy::PrefixPartial {
            min_prefix_ratio: 0.5,
            assembly_timeout: Duration::from_millis(60),
        }),
    )
    .expect("spawn rx");

    let tx_udp = UdpTransport::bind("127.0.0.1:0").await.expect("bind tx");
    let tx_transport = TailDroppingTransport {
        inner: tx_udp,
        keep_data_frags: 6, // Forward first 6 of 8 fragments, drop last 2
        data_sent: Arc::new(AtomicUsize::new(0)),
    };
    let tx = HermesPort::spawn(
        tx_transport,
        HermesPortConfig::new(404)
            .with_peer_addr(rx_addr)
            .with_max_fragment_payload(600),
    )
    .expect("spawn tx");

    tx.wait_ready(Duration::from_secs(2)).await.expect("tx ready");
    rx.wait_ready(Duration::from_secs(2)).await.expect("rx ready");

    // 4096-byte tensor split into 8 fragments (~584B each); last 2 dropped on the wire!
    let tensor: Vec<u8> = (0..1024u32)
        .flat_map(|i| ((i + 1) as f32).to_le_bytes())
        .collect();
    tx.send_latent([8, 128, 0, 0], DTYPE_FP32, Bytes::from(tensor.clone()))
        .await
        .expect("send fragmented tensor");

    let pkt = rx
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("partial prefix delivered after assembly timeout");
    assert_eq!(rx.stats().partial_packets_delivered, 1);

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
    assert_eq!(raw_bytes.len(), tensor.len());
    // High-importance leading channels survived intact; dropped trailing channels are zero-filled
    assert_eq!(&raw_bytes[..2048], &tensor[..2048]);
    assert!(raw_bytes[raw_bytes.len() - 256..].iter().all(|&b| b == 0));
}

#[tokio::test]
async fn queued_unicast_preserved_until_target_peer_handshakes() {
    // Worker A connects immediately; Worker B connects AFTER coordinator queues a unicast for B.
    let worker_a = HermesPort::bind_udp("127.0.0.1:0", 505, None)
        .await
        .expect("bind a");
    let mut worker_b = HermesPort::bind_udp("127.0.0.1:0", 505, None)
        .await
        .expect("bind b");
    let b_id = worker_b.node_id();
    let b_addr = worker_b.local_addr().to_string();

    let coordinator = HermesPort::bind_udp("127.0.0.1:0", 505, None)
        .await
        .expect("bind coord");

    // Queue unicast for Worker B BEFORE either peer connects
    coordinator
        .send_tokens_to(b_id, vec![42, 99], SendOptions::default())
        .await
        .expect("queue unicast for b");

    // Connect Worker A first: flushing ready outbound MUST NOT drop Worker B's queued packet!
    coordinator
        .add_peer(worker_a.local_addr().to_string())
        .await
        .expect("add a");
    coordinator
        .wait_peers(1, Duration::from_secs(2))
        .await
        .expect("a connected");

    // Now connect Worker B: Worker B must still receive the queued unicast!
    coordinator.add_peer(b_addr).await.expect("add b");
    coordinator
        .wait_peers(2, Duration::from_secs(2))
        .await
        .expect("b connected");

    let pkt_b = worker_b
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("b recv queued unicast");
    assert_eq!(pkt_b.payload, SemanticPayload::DiscreteTokens(vec![42, 99]));
}

/// Transport wrapper injecting artificial outbound send delay while leaving inbound recv instant,
/// proving full-duplex decoupling of `PortDriver` and `wire_writer_task`.
struct SlowSendTransport {
    inner: UdpTransport,
    send_delay: Duration,
}

#[async_trait]
impl Transport for SlowSendTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        let is_handshake = data.len() >= 4 && (data[3] & (1 << 2)) != 0;
        if !is_handshake {
            tokio::time::sleep(self.send_delay).await;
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
async fn full_duplex_inbound_not_blocked_by_slow_outbound_transport() {
    let peer_b = HermesPort::bind_udp("127.0.0.1:0", 606, None)
        .await
        .expect("bind b");
    let b_addr = peer_b.local_addr().to_string();

    let slow_a = SlowSendTransport {
        inner: UdpTransport::bind("127.0.0.1:0").await.expect("bind a"),
        send_delay: Duration::from_millis(30),
    };
    let mut peer_a = HermesPort::spawn(slow_a, HermesPortConfig::new(606).with_peer_addr(b_addr))
        .expect("spawn a");

    peer_a.wait_ready(Duration::from_secs(2)).await.expect("a ready");
    peer_b.wait_ready(Duration::from_secs(2)).await.expect("b ready");

    // Enqueue 15 outbound packets from A (15 * 30ms = 450ms total outbound writer time!)
    for i in 0..15u32 {
        peer_a.send_tokens(vec![i]).await.expect("a send");
    }

    // Immediately send an urgent inbound packet from B -> A
    let t0 = std::time::Instant::now();
    peer_b.send_tokens(vec![999_001]).await.expect("b send");
    let pkt = peer_a
        .recv_timeout(Duration::from_secs(2))
        .await
        .expect("a recv urgent");
    let elapsed = t0.elapsed();

    assert_eq!(pkt.payload, SemanticPayload::DiscreteTokens(vec![999_001]));
    assert!(
        elapsed < Duration::from_millis(120),
        "inbound recv stalled behind slow outbound sends: {elapsed:?}"
    );
}

#[tokio::test]
async fn high_concurrency_multi_task_send_recv_and_dynamic_peers() {
    let mut node_b = HermesPort::bind_udp("127.0.0.1:0", 707, None)
        .await
        .expect("bind b");
    let b_addr = node_b.local_addr().to_string();
    let b_id = node_b.node_id();

    let mut node_a = HermesPort::bind_udp("127.0.0.1:0", 707, Some(b_addr))
        .await
        .expect("bind a");
    let node_c = HermesPort::bind_udp("127.0.0.1:0", 707, None)
        .await
        .expect("bind c");
    let c_addr = node_c.local_addr().to_string();
    let c_id = node_c.node_id();

    node_a.wait_ready(Duration::from_secs(2)).await.expect("a ready");
    node_b.wait_ready(Duration::from_secs(2)).await.expect("b ready");

    // Spawn 4 concurrent producer tasks on A sending 40 packets each (160 total) to B
    let mut producers = Vec::new();
    for worker in 0..4u32 {
        let sender = node_a.sender();
        producers.push(tokio::spawn(async move {
            for i in 0..40u32 {
                sender
                    .send_tokens_to(b_id, vec![worker, i], SendOptions::default())
                    .await
                    .expect("concurrent send a->b");
            }
        }));
    }

    // Concurrently send 80 packets from B -> A
    let b_sender = node_b.sender();
    let b_producer = tokio::spawn(async move {
        for i in 0..80u32 {
            b_sender
                .send_tokens(vec![777, i])
                .await
                .expect("concurrent send b->a");
        }
    });

    // Concurrently add and remove peer C on A mid-flight
    let ctrl_sender = node_a.sender();
    let churn_task = tokio::spawn(async move {
        ctrl_sender.add_peer(c_addr).await.expect("add c");
        ctrl_sender
            .wait_peers(2, Duration::from_secs(2))
            .await
            .expect("c connected");
        ctrl_sender.remove_peer(c_id).await.expect("remove c");
    });

    // Concurrently drain both receivers
    let recv_b = tokio::spawn(async move {
        let mut count = 0usize;
        while count < 160 {
            let pkt = node_b
                .recv_timeout(Duration::from_secs(3))
                .await
                .expect("b recv concurrent");
            assert_eq!(pkt.header.task_id, 707);
            count += 1;
        }
        let stats = node_b.stats();
        (node_b, stats)
    });

    let recv_a = tokio::spawn(async move {
        let mut count = 0usize;
        while count < 80 {
            let pkt = node_a
                .recv_timeout(Duration::from_secs(3))
                .await
                .expect("a recv concurrent");
            assert_eq!(pkt.header.task_id, 707);
            count += 1;
        }
        let stats = node_a.stats();
        (node_a, stats)
    });

    for h in producers {
        h.await.expect("producer join");
    }
    b_producer.await.expect("b producer join");
    churn_task.await.expect("churn join");

    let (_node_b, stats_b) = recv_b.await.expect("recv b join");
    let (_node_a, stats_a) = recv_a.await.expect("recv a join");

    assert_eq!(stats_b.packets_received, 160);
    assert_eq!(stats_a.packets_received, 80);
    assert_eq!(stats_b.packets_dropped_crypto, 0);
    assert_eq!(stats_b.packets_dropped_replay, 0);
    assert_eq!(stats_a.packets_dropped_crypto, 0);
    assert_eq!(stats_a.packets_dropped_replay, 0);
}
