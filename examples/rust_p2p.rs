//! Pure-Rust two-node P2P encrypted semantic tensor exchange example.
//!
//! Run with: `cargo run --example rust_p2p`

use std::time::{Duration, Instant};

use bytes::Bytes;
use hermes_net::core::{HermesPort, SemanticPayload, DTYPE_FP32};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Spawn responder agent on an ephemeral loopback port
    let mut agent_beta = HermesPort::bind_udp("127.0.0.1:0", 101, None).await?;
    let beta_addr = agent_beta.local_addr().to_string();

    // 2. Spawn initiator agent pointing to beta; Ed25519 + X25519 handshake starts automatically
    let mut agent_alpha = HermesPort::bind_udp("127.0.0.1:0", 101, Some(beta_addr)).await?;

    agent_alpha.wait_ready(Duration::from_secs(2)).await?;
    agent_beta.wait_ready(Duration::from_secs(2)).await?;
    println!(
        "Forward-secret authenticated session established: {} <-> {}",
        agent_alpha.local_addr(),
        agent_beta.local_addr()
    );

    // 3. Exchange 100 rounds of 1x128 FP32 policy latent embeddings and report median RTT
    let latent_bytes: Vec<u8> = (0..128u32)
        .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
        .collect();
    let payload = Bytes::from(latent_bytes);

    let mut rtts_us = Vec::with_capacity(100);
    for _ in 0..100 {
        let t0 = Instant::now();
        agent_alpha
            .send_latent([1, 128, 1, 1], DTYPE_FP32, payload.clone())
            .await?;

        let req = agent_beta.recv_timeout(Duration::from_secs(2)).await?;
        let SemanticPayload::LatentTensor {
            dims,
            dtype,
            raw_bytes,
        } = req.payload
        else {
            panic!("expected LatentTensor payload");
        };

        agent_beta.send_latent(dims, dtype, raw_bytes).await?;
        let _reply = agent_alpha.recv_timeout(Duration::from_secs(2)).await?;
        rtts_us.push(t0.elapsed().as_micros());
    }

    rtts_us.sort_unstable();
    let median_us = rtts_us[rtts_us.len() / 2];
    let p99_us = rtts_us[(rtts_us.len() * 99) / 100];
    println!(
        "100 rounds of 1x128 FP32 AEAD-encrypted UDP echo complete: median RTT = {:.3} ms, p99 = {:.3} ms",
        median_us as f64 / 1000.0,
        p99_us as f64 / 1000.0
    );

    Ok(())
}
