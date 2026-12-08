//! Criterion latency & throughput benchmarks for Hermes-Net v0.1.0.
//!
//! Benchmarks:
//! 1. `crypto_seal_1x128_fp32`: SemanticPacket big-endian encode + ChaCha20-Poly1305 AEAD seal.
//! 2. `crypto_roundtrip_1x128_fp32`: Full seal + wire parse + AEAD decrypt + replay filter + decode.
//! 3. `udp_loopback_rtt_1x128_fp32`: End-to-end encrypted UDP echo RTT between two `HermesPort`s.

use std::time::Duration;

use bytes::Bytes;
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use hermes_net::core::{
    HermesPort, PacketHeader, SemanticPacket, SemanticPayload, DTYPE_FP32,
};
use hermes_net::guard::{cipher_from_key, ReplayFilter};

fn make_1x128_fp32_bytes() -> Bytes {
    let raw: Vec<u8> = (0..128u32)
        .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
        .collect();
    Bytes::from(raw)
}

fn bench_crypto_pipeline(c: &mut Criterion) {
    let mut group = c.benchmark_group("semantic_crypto_1x128_fp32");
    let tensor_bytes = make_1x128_fp32_bytes();
    group.throughput(Throughput::Bytes(tensor_bytes.len() as u64));

    let cipher = cipher_from_key(&[0x5Au8; 32]);
    let now = 1_700_000_000_000u64;
    let node_id = [0x11u8; 32];

    let mut seq_seal = 1u64;
    group.bench_function("seal_to_wire", |b| {
        b.iter(|| {
            let pkt = SemanticPacket {
                header: PacketHeader::new(0, 101, seq_seal, now, node_id),
                payload: SemanticPayload::LatentTensor {
                    dims: [1, 128, 1, 1],
                    dtype: DTYPE_FP32,
                    raw_bytes: tensor_bytes.clone(),
                },
            };
            seq_seal = seq_seal.wrapping_add(1);
            let wire = pkt.seal_to_wire(&cipher).expect("seal");
            black_box(wire);
        });
    });

    let mut seq_rt = 1u64;
    let mut replay = ReplayFilter::new(5_000);
    group.bench_function("seal_and_open_from_wire", |b| {
        b.iter(|| {
            let pkt = SemanticPacket {
                header: PacketHeader::new(0, 101, seq_rt, now, node_id),
                payload: SemanticPayload::LatentTensor {
                    dims: [1, 128, 1, 1],
                    dtype: DTYPE_FP32,
                    raw_bytes: tensor_bytes.clone(),
                },
            };
            seq_rt = seq_rt.wrapping_add(1);
            let wire = pkt.seal_to_wire(&cipher).expect("seal");
            let opened =
                SemanticPacket::open_from_wire(wire, &cipher, &mut replay, now).expect("open");
            black_box(opened);
        });
    });

    group.finish();
}

fn bench_udp_loopback_e2e(c: &mut Criterion) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");

    let (mut alpha, mut beta) = rt.block_on(async {
        let beta = HermesPort::bind_udp("127.0.0.1:0", 101, None)
            .await
            .expect("bind beta");
        let beta_addr = beta.local_addr().to_string();
        let alpha = HermesPort::bind_udp("127.0.0.1:0", 101, Some(beta_addr))
            .await
            .expect("bind alpha");
        alpha
            .wait_ready(Duration::from_secs(2))
            .await
            .expect("alpha ready");
        beta.wait_ready(Duration::from_secs(2))
            .await
            .expect("beta ready");
        (alpha, beta)
    });

    // Spawn echo responder on the Tokio runtime
    let echo_task = rt.spawn(async move {
        while let Some(pkt) = beta.recv().await {
            if let SemanticPayload::LatentTensor {
                dims,
                dtype,
                raw_bytes,
            } = pkt.payload
            {
                if beta.send_latent(dims, dtype, raw_bytes).await.is_err() {
                    break;
                }
            }
        }
    });

    let tensor_bytes = make_1x128_fp32_bytes();
    let mut group = c.benchmark_group("udp_loopback_e2e_1x128_fp32");
    group.throughput(Throughput::Bytes((tensor_bytes.len() * 2) as u64));
    group.sample_size(50);

    group.bench_function("encrypted_udp_echo_rtt", |b| {
        b.iter(|| {
            rt.block_on(async {
                alpha
                    .send_latent([1, 128, 1, 1], DTYPE_FP32, tensor_bytes.clone())
                    .await
                    .expect("send");
                let reply = alpha
                    .recv_timeout(Duration::from_secs(2))
                    .await
                    .expect("recv");
                black_box(reply);
            });
        });
    });

    group.finish();
    echo_task.abort();
}

criterion_group!(benches, bench_crypto_pipeline, bench_udp_loopback_e2e);
criterion_main!(benches);
