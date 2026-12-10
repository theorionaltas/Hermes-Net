//! Age of Incorrect Semantics (AoIS) event-triggered gating and freshness-first scheduling.
//!
//! Inspired by **AoIS** (*IEEE Trans. Wireless Commun.*, 2025; *arXiv:2508.12248*), this module
//! provides two lightweight, model-agnostic transmission control primitives:
//!
//! 1. [`SemanticGate`]: Evaluates whether a newly encoded latent vector has drifted enough in
//!    semantic space relative to elapsed time to justify transmission under a scale-invariant
//!    Lyapunov virtual-queue bandwidth budget:
//!    `Δ_AoIS = exp(b * Δt) * (1 - Sim(z_t, z_last))`.
//! 2. [`OutboundQueuePolicy`]: Configures [`crate::HermesPort`] to either preserve legacy FIFO
//!    semantics or apply **Freshness-First (Latest-Wins)** overwriting per `(target, task_id)`
//!    for non-critical state streams before AEAD sequence assignment.
//!
//! # Example
//!
//! ```rust
//! use std::time::Duration;
//! use hermes_core::{SemanticGate, SemanticGateConfig};
//!
//! let cfg = SemanticGateConfig::with_budget(32_000.0)
//!     .with_min_aois_threshold(0.05)
//!     .with_max_silence(Duration::from_secs(2));
//! let mut gate = SemanticGate::new(cfg);
//!
//! // First embedding transmits immediately.
//! assert!(gate.evaluate(&[1.0, 0.0, 0.0, 0.0], 512).should_send);
//! // Virtually identical embedding immediately afterward is suppressed.
//! assert!(!gate.evaluate(&[0.999, 0.01, 0.0, 0.0], 512).should_send);
//! // Orthogonal semantic shift triggers immediately.
//! assert!(gate.evaluate(&[0.0, 1.0, 0.0, 0.0], 512).should_send);
//! ```

use std::time::{Duration, Instant};

/// Outbound queue scheduling policy for [`crate::HermesPort`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum OutboundQueuePolicy {
    /// Strict FIFO delivery for all messages (default; 100% compatible with `v0.1`/`v0.2`).
    #[default]
    Fifo,
    /// AoIS-aware freshness scheduling: `FLAG_CRITICAL_CONTROL` messages remain strictly FIFO
    /// and preemptive, while queued non-critical updates for the same `(target, task_id)` are
    /// overwritten in-place by the freshest state before AEAD sequence allocation.
    FreshnessLatestPerTask,
}

/// Configuration for [`SemanticGate`], balancing semantic novelty against a bandwidth budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemanticGateConfig {
    /// Exponential time-aging factor `b >= 0` in `exp(b * Δt_sec)`.
    pub aging_rate: f32,
    /// Minimum AoIS urgency score required to transmit when the virtual queue is empty.
    pub min_aois_threshold: f32,
    /// Lyapunov drift-plus-penalty weight `V > 0` trading off semantic freshness vs. burst smoothing.
    pub lyapunov_v: f64,
    /// Target long-term average bandwidth budget `c_max` in bytes per second.
    pub budget_bytes_per_sec: f64,
    /// Maximum silence interval before forcing a state refresh regardless of cosine drift.
    pub max_silence: Duration,
}

impl Default for SemanticGateConfig {
    fn default() -> Self {
        Self {
            aging_rate: 1.0,
            min_aois_threshold: 0.05,
            lyapunov_v: 0.5,
            budget_bytes_per_sec: 64_000.0,
            max_silence: Duration::from_secs(2),
        }
    }
}

impl SemanticGateConfig {
    /// Creates a [`SemanticGateConfig`] targeting the given long-term byte budget per second.
    pub fn with_budget(budget_bytes_per_sec: f64) -> Self {
        Self {
            budget_bytes_per_sec: budget_bytes_per_sec.max(1.0),
            ..Self::default()
        }
    }

    /// Sets the exponential time-aging factor `b >= 0`.
    pub fn with_aging_rate(mut self, aging_rate: f32) -> Self {
        self.aging_rate = aging_rate.max(0.0);
        self
    }

    /// Sets the minimum AoIS urgency threshold required to transmit.
    pub fn with_min_aois_threshold(mut self, threshold: f32) -> Self {
        self.min_aois_threshold = threshold.clamp(0.0, 2.0);
        self
    }

    /// Sets the Lyapunov drift-plus-penalty weight `V > 0` (larger `V` favors semantic freshness
    /// over strict burst smoothing; default `0.5`).
    pub fn with_lyapunov_v(mut self, v: f64) -> Self {
        self.lyapunov_v = v.max(1e-6);
        self
    }

    /// Sets the maximum silence duration before a forced semantic refresh.
    pub fn with_max_silence(mut self, max_silence: Duration) -> Self {
        self.max_silence = max_silence;
        self
    }
}

/// Evaluation outcome returned by [`SemanticGate::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GateDecision {
    /// `true` if the candidate latent vector should be transmitted now.
    pub should_send: bool,
    /// Computed AoIS urgency score `exp(b * Δt) * (1 - Sim)`.
    pub aois_score: f32,
    /// Cosine similarity between the candidate vector and the last transmitted vector (`-1.0..=1.0`).
    pub cosine_similarity: f32,
    /// Current Lyapunov virtual queue backlog in bytes after draining/updating.
    pub virtual_queue_bytes: f64,
}

/// Model-agnostic, stateful AoIS event-triggered semantic transmission gate.
///
/// Suppresses redundant updates when consecutive latent vectors remain semantically close while
/// smoothly permitting bursts on sudden semantic shifts under a Lyapunov virtual-queue budget.
#[derive(Debug, Clone)]
pub struct SemanticGate {
    config: SemanticGateConfig,
    last_sent: Option<Vec<f32>>,
    last_sent_at: Option<Instant>,
    last_eval_at: Option<Instant>,
    virtual_queue_bytes: f64,
}

impl SemanticGate {
    /// Creates a new [`SemanticGate`] with the given configuration.
    pub fn new(config: SemanticGateConfig) -> Self {
        Self {
            config,
            last_sent: None,
            last_sent_at: None,
            last_eval_at: None,
            virtual_queue_bytes: 0.0,
        }
    }

    /// Returns the active gate configuration.
    pub fn config(&self) -> SemanticGateConfig {
        self.config
    }

    /// Returns the current Lyapunov virtual queue level in bytes.
    pub fn virtual_queue_bytes(&self) -> f64 {
        self.virtual_queue_bytes
    }

    /// Resets gate history and drains the virtual queue back to zero.
    pub fn reset(&mut self) {
        self.last_sent = None;
        self.last_sent_at = None;
        self.last_eval_at = None;
        self.virtual_queue_bytes = 0.0;
    }

    /// Evaluates a candidate `FP32` latent vector against the current wall clock (`Instant::now()`).
    pub fn evaluate(&mut self, latent: &[f32], cost_bytes: usize) -> GateDecision {
        self.evaluate_at(latent, cost_bytes, Instant::now())
    }

    /// Deterministic evaluation against an explicit monotonic `now` timestamp (ideal for tests
    /// and reproducible discrete-time simulations).
    pub fn evaluate_at(&mut self, latent: &[f32], cost_bytes: usize, now: Instant) -> GateDecision {
        // Drain Lyapunov virtual queue according to elapsed time since last evaluation.
        if let Some(prev_eval) = self.last_eval_at {
            let dt_eval = now.saturating_duration_since(prev_eval).as_secs_f64();
            self.virtual_queue_bytes =
                (self.virtual_queue_bytes - self.config.budget_bytes_per_sec * dt_eval).max(0.0);
        }
        self.last_eval_at = Some(now);

        let cost = cost_bytes.max(1) as f64;

        let (cosine_similarity, aois_score, force_send) = match (&self.last_sent, self.last_sent_at)
        {
            (Some(prev), Some(sent_at)) if prev.len() == latent.len() => {
                let sim = cosine_similarity_f32(prev, latent);
                let dt_sent = now.saturating_duration_since(sent_at);
                let dt_sec = dt_sent.as_secs_f32().min(60.0);
                let age_factor = (self.config.aging_rate * dt_sec).min(20.0).exp();
                let drift = (1.0 - sim).clamp(0.0, 2.0);
                let score = age_factor * drift;
                let silence_expired =
                    !self.config.max_silence.is_zero() && dt_sent >= self.config.max_silence;
                (sim, score, silence_expired)
            }
            // First vector or dimension change always transmits immediately.
            _ => (0.0, 1.0, true),
        };

        // Scale-invariant Lyapunov drift-plus-penalty trigger:
        // express virtual queue backlog in seconds of bandwidth debt so threshold behavior is
        // invariant across packet sizes (128 B .. 128 KB) and link speeds (KB/s .. GB/s).
        let queue_debt_sec = self.virtual_queue_bytes / self.config.budget_bytes_per_sec.max(1.0);
        let penalty_threshold = queue_debt_sec / self.config.lyapunov_v.max(1e-6);
        let effective_threshold = penalty_threshold.max(self.config.min_aois_threshold as f64);
        let should_send = force_send || (aois_score as f64) >= effective_threshold;

        if should_send {
            self.virtual_queue_bytes += cost;
            self.last_sent = Some(latent.to_vec());
            self.last_sent_at = Some(now);
        }

        GateDecision {
            should_send,
            aois_score,
            cosine_similarity,
            virtual_queue_bytes: self.virtual_queue_bytes,
        }
    }
}

/// Computes cosine similarity in `[-1.0, 1.0]` between equal-length `f32` slices without NaNs.
pub fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom <= 1e-12 {
        // Two near-zero vectors carry identical silence semantics.
        if norm_a <= 1e-12 && norm_b <= 1e-12 {
            1.0
        } else {
            0.0
        }
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_redundant_embeddings_and_triggers_on_semantic_shift() {
        let cfg = SemanticGateConfig::with_budget(10_000.0)
            .with_min_aois_threshold(0.05)
            .with_max_silence(Duration::from_secs(5));
        let mut gate = SemanticGate::new(cfg);
        let t0 = Instant::now();

        let base = vec![1.0f32, 0.0, 0.0, 0.0];
        // First transmission always passes.
        let d0 = gate.evaluate_at(&base, 512, t0);
        assert!(d0.should_send);

        // Nearly identical vector 50ms later is suppressed.
        let slight = vec![0.999f32, 0.01, 0.0, 0.0];
        let d1 = gate.evaluate_at(&slight, 512, t0 + Duration::from_millis(50));
        assert!(!d1.should_send);
        assert!(d1.cosine_similarity > 0.99);

        // Sudden orthogonal semantic shift triggers immediately.
        let shifted = vec![0.0f32, 1.0, 0.0, 0.0];
        let d2 = gate.evaluate_at(&shifted, 512, t0 + Duration::from_millis(100));
        assert!(d2.should_send);
        assert!(d2.cosine_similarity.abs() < 1e-3);
    }

    #[test]
    fn lyapunov_virtual_queue_throttles_bursts_and_recovers_over_time() {
        let cfg = SemanticGateConfig::with_budget(2_000.0)
            .with_lyapunov_v(0.5)
            .with_min_aois_threshold(0.02)
            .with_max_silence(Duration::from_secs(10));
        let mut gate = SemanticGate::new(cfg);
        let t0 = Instant::now();

        // Send rapid mildly-drifting 1 KB vectors every 10ms (100 KB/s >> 2 KB/s budget).
        let mut sent = 0usize;
        for step in 0..40u64 {
            let angle = (step as f32) * 0.25;
            let vec = vec![angle.cos(), angle.sin(), 0.2, 0.1];
            let dec = gate.evaluate_at(&vec, 1024, t0 + Duration::from_millis(step * 10));
            if dec.should_send {
                sent += 1;
            }
        }
        assert!(
            sent < 20,
            "expected Lyapunov virtual queue to throttle burst; sent {sent}/40"
        );

        // After 5 seconds of idle drain, virtual queue returns to 0.
        let idle = gate.evaluate_at(&[1.0, 0.0, 0.0, 0.0], 512, t0 + Duration::from_secs(6));
        assert!(idle.virtual_queue_bytes <= 512.0 + 1e-6);
    }
}
