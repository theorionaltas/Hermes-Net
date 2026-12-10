//! Reproducible `v0.3.0` ablation benchmark comparing Baseline FIFO/No-FEC vs.
//! Hermes-Net `v0.3.0` (Prefix UEP-FEC + ISFR PrefixPartial + AoIS Freshness + SemanticGate)
//! over a 15% packet-loss, 15ms-delay `LossyTransport` link.
//!
//! Run with:
//! `cargo run --release --example v030_semantic_control_bench`

use std::time::{Duration, Instant};

use bytes::Bytes;
use hermes_net::core::{
    cosine_similarity_f32, DeliveryPolicy, FecConfig, HermesPort, HermesPortConfig,
    OutboundQueuePolicy, SemanticGate, SemanticGateConfig, SemanticPayload, DTYPE_FP32,
};
use hermes_net::transport::{LossyConfig, LossyTransport, UdpTransport};

/// Synthesizes an ISFR-style importance-ordered `(16, 128)` latent feature tensor (8 KiB)
/// where leading channels carry exponentially higher semantic energy (>85% in first half).
fn make_isfr_latent(regime: usize, jitter: f32) -> Vec<f32> {
    let mut v = Vec::with_capacity(16 * 128);
    for ch in 0..16usize {
        let weight = (-0.22 * (ch as f32)).exp();
        for d in 0..128usize {
            let phase = ((regime * 31 + ch * 7 + d) as f32) * 0.17;
            v.push(weight * phase.sin() + jitter * 0.005);
        }
    }
    v
}

async fn run_scenario(
    label: &str,
    enable_v030: bool,
    drop_rate: f64,
    total_steps: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let rx_cfg = if enable_v030 {
        HermesPortConfig::new(900)
            .with_delivery_policy(DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.45,
                assembly_timeout: Duration::from_millis(120),
            })
            .with_telemetry_interval(Some(Duration::from_millis(60)))
    } else {
        HermesPortConfig::new(900)
            .with_delivery_policy(DeliveryPolicy::CompleteOnly {
                assembly_timeout: Duration::from_millis(120),
            })
            .with_telemetry_interval(None)
    };

    let mut rx = HermesPort::spawn(UdpTransport::bind("127.0.0.1:0").await?, rx_cfg)?;
    let rx_addr = rx.local_addr().to_string();

    let lossy = LossyTransport::new(
        UdpTransport::bind("127.0.0.1:0").await?,
        LossyConfig {
            drop_rate,
            delay: Duration::from_millis(2),
        },
    );

    let mut tx_cfg = HermesPortConfig::new(900)
        .with_peer_addr(rx_addr)
        .with_max_fragment_payload(1200);
    if enable_v030 {
        tx_cfg = tx_cfg
            .with_queue_policy(OutboundQueuePolicy::FreshnessLatestPerTask)
            .with_fec(Some(FecConfig::new(0.5, 0.5)))
            .with_telemetry_interval(Some(Duration::from_millis(60)));
    } else {
        tx_cfg = tx_cfg.with_telemetry_interval(None);
    }

    let tx = HermesPort::spawn(lossy, tx_cfg)?;
    tx.wait_ready(Duration::from_secs(3)).await?;
    rx.wait_ready(Duration::from_secs(3)).await?;

    let mut gate = SemanticGate::new(
        SemanticGateConfig::with_budget(120_000.0)
            .with_min_aois_threshold(0.04)
            .with_max_silence(Duration::from_millis(400)),
    );

    let mut sent_refs: Vec<Vec<f32>> = Vec::new();
    let t0 = Instant::now();
    for step in 0..total_steps {
        let regime = step / 4; // regime changes every 4 steps
        let latent = make_isfr_latent(regime, (step % 4) as f32);
        let should_send = if enable_v030 {
            gate.evaluate_at(
                &latent,
                latent.len() * 4,
                t0 + Duration::from_millis(step as u64 * 20),
            )
            .should_send
        } else {
            true
        };
        if should_send {
            let bytes: Vec<u8> = latent.iter().flat_map(|x| x.to_le_bytes()).collect();
            tx.send_latent([16, 128, 0, 0], DTYPE_FP32, Bytes::from(bytes))
                .await?;
            sent_refs.push(latent);
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // Drain delivered packets after final send.
    let mut delivered_sims = Vec::new();
    while let Ok(pkt) = rx.recv_timeout(Duration::from_millis(250)).await {
        if let SemanticPayload::LatentTensor { raw_bytes, .. } = pkt.payload {
            let decoded: Vec<f32> = raw_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            // Compare against best-matching transmitted regime vector.
            let best_sim = sent_refs
                .iter()
                .map(|r| cosine_similarity_f32(r, &decoded))
                .fold(-1.0f32, f32::max);
            delivered_sims.push(best_sim);
        }
    }

    let rx_stats = rx.stats();
    let tx_stats = tx.stats();
    let delivery_rate = if sent_refs.is_empty() {
        0.0
    } else {
        (delivered_sims.len() as f32 / sent_refs.len() as f32) * 100.0
    };
    let mean_cos = if delivered_sims.is_empty() {
        0.0
    } else {
        delivered_sims.iter().sum::<f32>() / delivered_sims.len() as f32
    };

    println!(
        "{label:<36} | attempted={total_steps:>2} sent={:>2} | delivered={:>2} ({delivery_rate:>5.1}%) | mean_cos={mean_cos:.4} | fec_rec={:>2} partial={:>2} stale_skip={:>2}",
        sent_refs.len(),
        delivered_sims.len(),
        rx_stats.fec_fragments_recovered,
        rx_stats.partial_packets_delivered,
        tx_stats.packets_superseded_stale
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Hermes-Net v0.3.0 Semantic Transmission Control Ablation (8 KiB ISFR Latent, 15% UDP Loss, 2ms/pkt Delay) ===");
    run_scenario("Baseline (FIFO, CompleteOnly, NoFEC)", false, 0.15, 24).await?;
    run_scenario("Hermes v0.3.0 (AoIS+UEP-FEC+Partial)", true, 0.15, 24).await?;
    Ok(())
}
