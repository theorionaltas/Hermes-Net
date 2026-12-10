//! Encrypted cross-layer link telemetry and Semantic Adaptive Bitrate (ABR) advice.
//!
//! Inspired by **GoAgentNet** (*arXiv:2512.01035*, Chen et al., 2025), this module exposes
//! real-time network observations (EWMA RTT, jitter, peer-observed loss rate, and outbound
//! queue backlog) upward to semantic encoders via [`LinkMetrics`] and [`LinkAdvice`].
//!
//! All [`TelemetryFrame`] probes and echoes travel inside AEAD-encrypted [`crate::FLAG_TELEMETRY`]
//! frames (`GuardedPacket<Encrypted>`), preventing unauthenticated downgrade attacks.
//!
//! # Example
//!
//! ```rust
//! use hermes_core::{compute_link_advice, RecommendedQuantize, TelemetryFrame};
//!
//! let probe = TelemetryFrame {
//!     is_echo: false,
//!     probe_id: 1,
//!     echo_ts_ms: 1_700_000_000_000,
//!     rx_loss_ppm: 0,
//!     rx_packets_delta: 0,
//! };
//! let bytes = probe.encode();
//! assert_eq!(TelemetryFrame::decode(&bytes).expect("decode"), probe);
//! ```

use bytes::{BufMut, Bytes, BytesMut};

use crate::error::{HermesError, HermesResult};

/// Fixed big-endian wire length in bytes of a decrypted [`TelemetryFrame`].
pub const TELEMETRY_FRAME_LEN: usize = 24;

/// Compact 24-byte big-endian control frame carried inside AEAD-encrypted `FLAG_TELEMETRY` packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TelemetryFrame {
    /// `false` for an outbound probe, `true` for the peer's encrypted echo reply.
    pub is_echo: bool,
    /// Monotonic per-peer probe identifier.
    pub probe_id: u32,
    /// Sender UNIX timestamp in milliseconds echoed verbatim to compute round-trip latency.
    pub echo_ts_ms: u64,
    /// Receiver's observed inbound packet loss rate from this peer in parts-per-million (`0..=1_000_000`).
    pub rx_loss_ppm: u32,
    /// Number of authenticated inbound packets observed by the receiver during the loss window.
    pub rx_packets_delta: u32,
}

impl TelemetryFrame {
    /// Serializes the telemetry frame into its exact 24-byte big-endian wire body.
    pub fn encode(&self) -> Bytes {
        let mut buf = BytesMut::with_capacity(TELEMETRY_FRAME_LEN);
        buf.put_u8(u8::from(self.is_echo));
        buf.put_slice(&[0u8; 3]);
        buf.put_u32(self.probe_id);
        buf.put_u64(self.echo_ts_ms);
        buf.put_u32(self.rx_loss_ppm.min(1_000_000));
        buf.put_u32(self.rx_packets_delta);
        buf.freeze()
    }

    /// Decodes a 24-byte big-endian telemetry frame from an AEAD-decrypted body.
    pub fn decode(body: &[u8]) -> HermesResult<Self> {
        if body.len() != TELEMETRY_FRAME_LEN {
            return Err(HermesError::MalformedPacket(format!(
                "invalid telemetry frame length: expected {TELEMETRY_FRAME_LEN}, got {}",
                body.len()
            )));
        }
        let is_echo = match body[0] {
            0 => false,
            1 => true,
            other => {
                return Err(HermesError::MalformedPacket(format!(
                    "invalid telemetry frame flag byte {other}"
                )));
            }
        };
        let probe_id = u32::from_be_bytes(body[4..8].try_into().expect("4 bytes"));
        let echo_ts_ms = u64::from_be_bytes(body[8..16].try_into().expect("8 bytes"));
        let rx_loss_ppm = u32::from_be_bytes(body[16..20].try_into().expect("4 bytes")).min(1_000_000);
        let rx_packets_delta = u32::from_be_bytes(body[20..24].try_into().expect("4 bytes"));

        Ok(Self {
            is_echo,
            probe_id,
            echo_ts_ms,
            rx_loss_ppm,
            rx_packets_delta,
        })
    }
}

/// Real-time per-peer network telemetry snapshot exported upward from [`crate::HermesPort`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LinkMetrics {
    /// Authenticated 32-byte Ed25519 Node ID of the peer.
    pub peer_node_id: [u8; 32],
    /// Smoothed round-trip time in milliseconds (EWMA).
    pub srtt_ms: f32,
    /// Smoothed round-trip jitter in milliseconds (EWMA absolute deviation).
    pub jitter_ms: f32,
    /// Peer-reported inbound packet loss fraction (`0.0..=1.0`).
    pub loss_rate: f32,
    /// Current number of outbound messages waiting in the local scheduler.
    pub outbound_backlog: usize,
    /// Total number of authenticated telemetry echo samples incorporated so far.
    pub samples: u64,
}

/// Recommended tensor quantization tier computed by [`LinkAdvice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecommendedQuantize {
    /// Full-precision 32-bit floating point (healthy low-loss link).
    Fp32,
    /// Half-precision IEEE 754 `FP16` (2× bandwidth reduction for moderate loss/congestion).
    Fp16,
    /// Symmetric per-tensor `QINT8` (~4× bandwidth reduction for degraded/lossy links).
    QInt8,
}

impl RecommendedQuantize {
    /// Returns the canonical string identifier compatible with `hermes-py` (`"fp32"`, `"fp16"`, `"int8"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::QInt8 => "int8",
        }
    }
}

/// Actionable cross-layer Semantic Adaptive Bitrate (ABR) recommendation for upper neural encoders.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LinkAdvice {
    /// Authenticated 32-byte Ed25519 Node ID of the peer this recommendation targets.
    pub peer_node_id: [u8; 32],
    /// Recommended online quantization tier (`Fp32`, `Fp16`, or `QInt8`).
    pub quantize: RecommendedQuantize,
    /// Recommended ISFR leading feature prefix retention ratio (`0.25..=1.0`).
    pub prefix_ratio: f32,
    /// Recommended Prefix UEP-FEC parity ratio (`0.0..=0.5`).
    pub fec_parity_ratio: f32,
    /// Underlying measured [`LinkMetrics`] snapshot backing this recommendation.
    pub metrics: LinkMetrics,
}

/// Computes actionable [`LinkAdvice`] from a [`LinkMetrics`] snapshot.
pub fn compute_link_advice(metrics: LinkMetrics) -> LinkAdvice {
    let (quantize, prefix_ratio, fec_parity_ratio) =
        if metrics.loss_rate >= 0.10 || metrics.outbound_backlog >= 16 || metrics.srtt_ms >= 150.0 {
            (RecommendedQuantize::QInt8, 0.50, 0.50)
        } else if metrics.loss_rate >= 0.02
            || metrics.outbound_backlog >= 4
            || metrics.srtt_ms >= 50.0
        {
            (RecommendedQuantize::Fp16, 0.75, 0.25)
        } else {
            (RecommendedQuantize::Fp32, 1.0, 0.0)
        };

    LinkAdvice {
        peer_node_id: metrics.peer_node_id,
        quantize,
        prefix_ratio,
        fec_parity_ratio,
        metrics,
    }
}

/// Per-peer passive sequence-loss & active EWMA RTT tracker owned by `PortDriver`.
#[derive(Debug, Default)]
pub(crate) struct PeerTelemetryTracker {
    // Passive inbound sequence tracking (measuring peer -> local link loss).
    rx_window_base_seq: Option<u64>,
    rx_highest_seq: u64,
    rx_window_received: u64,
    last_rx_loss_ppm: u32,

    // Active probe / echo state (measuring local <-> peer RTT and local -> peer loss).
    next_probe_id: u32,
    srtt_ms: f32,
    jitter_ms: f32,
    peer_loss_rate: f32,
    samples: u64,
}

impl PeerTelemetryTracker {
    pub(crate) fn new() -> Self {
        Self {
            next_probe_id: 1,
            ..Self::default()
        }
    }

    /// Records an authenticated, replay-verified inbound packet sequence number.
    pub(crate) fn record_inbound_seq(&mut self, seq: u64) {
        match self.rx_window_base_seq {
            None => {
                self.rx_window_base_seq = Some(seq);
                self.rx_highest_seq = seq;
                self.rx_window_received = 1;
            }
            Some(_) => {
                if seq > self.rx_highest_seq {
                    self.rx_highest_seq = seq;
                }
                self.rx_window_received = self.rx_window_received.saturating_add(1);
            }
        }
    }

    /// Computes and rolls over the passive inbound loss window `(loss_ppm, packets_received)`.
    fn sample_rx_loss_window(&mut self) -> (u32, u32) {
        let Some(base) = self.rx_window_base_seq else {
            return (self.last_rx_loss_ppm, 0);
        };
        let expected = self.rx_highest_seq.saturating_sub(base).saturating_add(1);
        if expected == 0 {
            return (self.last_rx_loss_ppm, 0);
        }
        let received = self.rx_window_received.min(expected);
        let lost = expected.saturating_sub(received);
        let loss_ppm = ((lost.saturating_mul(1_000_000)) / expected).min(1_000_000) as u32;
        self.last_rx_loss_ppm = loss_ppm;

        // Roll window forward once enough packets have been observed so recovery is visible promptly.
        let delta = self.rx_window_received.min(u32::MAX as u64) as u32;
        if expected >= 8 {
            self.rx_window_base_seq = Some(self.rx_highest_seq.saturating_add(1));
            self.rx_window_received = 0;
        }
        (loss_ppm, delta)
    }

    /// Creates an outbound encrypted telemetry probe for this peer without consuming the local
    /// inbound loss window (only echo replies report and roll the RX loss window).
    pub(crate) fn build_probe(&mut self, now_ms: u64) -> TelemetryFrame {
        let probe_id = self.next_probe_id;
        self.next_probe_id = self.next_probe_id.wrapping_add(1);
        TelemetryFrame {
            is_echo: false,
            probe_id,
            echo_ts_ms: now_ms,
            rx_loss_ppm: self.last_rx_loss_ppm,
            rx_packets_delta: 0,
        }
    }

    /// Creates an encrypted echo reply carrying the peer's probe timestamp and our observed loss.
    pub(crate) fn build_echo(&mut self, probe: &TelemetryFrame) -> TelemetryFrame {
        let (rx_loss_ppm, rx_packets_delta) = self.sample_rx_loss_window();
        TelemetryFrame {
            is_echo: true,
            probe_id: probe.probe_id,
            echo_ts_ms: probe.echo_ts_ms,
            rx_loss_ppm,
            rx_packets_delta,
        }
    }

    /// Incorporates an authenticated echo reply to update EWMA RTT, jitter, and peer loss rate.
    pub(crate) fn record_echo(&mut self, echo: &TelemetryFrame, now_ms: u64) {
        let sample_rtt = now_ms.saturating_sub(echo.echo_ts_ms) as f32;
        let sample_loss = (echo.rx_loss_ppm as f32) / 1_000_000.0;

        if self.samples == 0 {
            self.srtt_ms = sample_rtt;
            self.jitter_ms = 0.0;
            self.peer_loss_rate = sample_loss;
        } else {
            let err = (sample_rtt - self.srtt_ms).abs();
            self.jitter_ms = 0.75 * self.jitter_ms + 0.25 * err;
            self.srtt_ms = 0.80 * self.srtt_ms + 0.20 * sample_rtt;
            if echo.rx_packets_delta > 0 || sample_loss > 0.0 {
                self.peer_loss_rate = 0.70 * self.peer_loss_rate + 0.30 * sample_loss;
            }
        }
        self.samples = self.samples.saturating_add(1);
    }

    /// Produces an immutable [`LinkMetrics`] snapshot for this peer.
    pub(crate) fn metrics(&self, peer_node_id: [u8; 32], outbound_backlog: usize) -> LinkMetrics {
        LinkMetrics {
            peer_node_id,
            srtt_ms: self.srtt_ms,
            jitter_ms: self.jitter_ms,
            loss_rate: self.peer_loss_rate,
            outbound_backlog,
            samples: self.samples,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_frame_roundtrip_and_malformed_rejection() {
        let frame = TelemetryFrame {
            is_echo: true,
            probe_id: 99,
            echo_ts_ms: 1_700_000_123_456,
            rx_loss_ppm: 125_000,
            rx_packets_delta: 64,
        };
        let encoded = frame.encode();
        assert_eq!(encoded.len(), TELEMETRY_FRAME_LEN);
        let decoded = TelemetryFrame::decode(&encoded).expect("decode");
        assert_eq!(decoded, frame);

        assert!(TelemetryFrame::decode(&encoded[..10]).is_err());
    }

    #[test]
    fn passive_loss_tracker_and_abr_advice_tiers() {
        let mut rx = PeerTelemetryTracker::new();
        // Receive 80 out of 100 sequence numbers (20% loss).
        for seq in 1..=100u64 {
            if !seq.is_multiple_of(5) {
                rx.record_inbound_seq(seq);
            }
        }

        let mut tx = PeerTelemetryTracker::new();
        let probe = tx.build_probe(1_000);
        let echo = rx.build_echo(&probe);
        assert!((echo.rx_loss_ppm as f32 / 1_000_000.0 - 0.20).abs() < 0.02);

        tx.record_echo(&echo, 1_045); // 45 ms RTT, ~20% loss
        let metrics = tx.metrics([0xAA; 32], 0);
        assert_eq!(metrics.samples, 1);
        assert!((metrics.srtt_ms - 45.0).abs() < 0.1);
        assert!((metrics.loss_rate - 0.20).abs() < 0.02);

        let advice = compute_link_advice(metrics);
        assert_eq!(advice.quantize, RecommendedQuantize::QInt8);
        assert_eq!(advice.prefix_ratio, 0.50);
        assert_eq!(advice.fec_parity_ratio, 0.50);
    }

    #[test]
    fn outbound_probe_does_not_clobber_inbound_loss_window_before_echo() {
        let mut peer_b = PeerTelemetryTracker::new();
        // Drop seq 4, 8, 12, 16, 20 -> 5 lost out of 21 observed span (23.8% loss).
        for seq in 1..=21u64 {
            if !seq.is_multiple_of(4) {
                peer_b.record_inbound_seq(seq);
            }
        }
        // Peer B emits its own outbound probe before echoing Peer A's probe.
        let _b_probe = peer_b.build_probe(2_000);

        let a_probe = TelemetryFrame {
            is_echo: false,
            probe_id: 7,
            echo_ts_ms: 2_005,
            rx_loss_ppm: 0,
            rx_packets_delta: 0,
        };
        let echo = peer_b.build_echo(&a_probe);
        assert_eq!(echo.rx_packets_delta, 16);
        assert!((echo.rx_loss_ppm as f32 / 1_000_000.0 - (5.0 / 21.0)).abs() < 0.005);
    }
}
