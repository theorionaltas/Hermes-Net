//! 64-bit sliding-window sequence tracker with clock-drift rejection for replay defense.

/// Tracks seen packet sequence numbers in a 64-bit sliding bitmap and enforces a maximum
/// clock drift window to defend against replay and out-of-window injection attacks.
#[derive(Debug, Clone)]
pub struct ReplayFilter {
    last_seq: u64,
    window_bitmap: u64,
    max_time_drift_ms: u64,
}

impl ReplayFilter {
    /// Creates a new replay filter with the given maximum allowed clock drift in milliseconds.
    pub fn new(max_time_drift_ms: u64) -> Self {
        Self {
            last_seq: 0,
            window_bitmap: 0,
            max_time_drift_ms,
        }
    }

    /// Returns the highest accepted sequence number so far.
    pub fn last_seq(&self) -> u64 {
        self.last_seq
    }

    /// Returns the configured maximum clock drift bound in milliseconds.
    pub fn max_time_drift_ms(&self) -> u64 {
        self.max_time_drift_ms
    }

    /// Non-mutating pre-check to test whether `(seq, timestamp_ms)` would be accepted without
    /// mutating filter state (useful before cryptographic verification completes).
    pub fn would_accept(&self, seq: u64, timestamp_ms: u64, current_time_ms: u64) -> bool {
        if current_time_ms.abs_diff(timestamp_ms) > self.max_time_drift_ms {
            return false;
        }
        if seq > self.last_seq {
            true
        } else {
            let diff = self.last_seq - seq;
            diff < 64 && (self.window_bitmap & (1u64 << diff)) == 0
        }
    }

    /// Checks timestamp drift and sequence uniqueness, updating the sliding window on acceptance.
    ///
    /// Returns `true` if the packet is fresh and accepted, or `false` if it is a replay,
    /// too old (`last_seq - seq >= 64`), or outside `max_time_drift_ms`.
    pub fn check_and_update(&mut self, seq: u64, timestamp_ms: u64, current_time_ms: u64) -> bool {
        if current_time_drift_exceeded(timestamp_ms, current_time_ms, self.max_time_drift_ms) {
            return false;
        }
        if seq > self.last_seq {
            let shift = seq - self.last_seq;
            if shift < 64 {
                self.window_bitmap = (self.window_bitmap << shift) | 1;
            } else {
                self.window_bitmap = 1;
            }
            self.last_seq = seq;
            true
        } else {
            let diff = self.last_seq - seq;
            if diff >= 64 || (self.window_bitmap & (1u64 << diff)) != 0 {
                false
            } else {
                self.window_bitmap |= 1u64 << diff;
                true
            }
        }
    }
}

#[inline]
fn current_time_drift_exceeded(timestamp_ms: u64, current_time_ms: u64, max_drift_ms: u64) -> bool {
    current_time_ms.abs_diff(timestamp_ms) > max_drift_ms
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;

    #[test]
    fn monotonic_and_duplicate_rejection() {
        let mut filter = ReplayFilter::new(5_000);
        let now = 1_700_000_000_000u64;

        for seq in 0..100u64 {
            assert!(filter.check_and_update(seq, now, now));
            // Immediate replay must be rejected
            assert!(!filter.check_and_update(seq, now, now));
        }
    }

    #[test]
    fn out_of_order_within_window_and_outside_window() {
        let mut filter = ReplayFilter::new(5_000);
        let now = 1_700_000_000_000u64;

        assert!(filter.check_and_update(100, now, now));
        // Sequence 37 is at diff = 63 (oldest valid slot inside 64-bit window)
        assert!(filter.check_and_update(37, now, now));
        assert!(!filter.check_and_update(37, now, now));
        // Sequence 36 is at diff = 64 (outside window) -> rejected
        assert!(!filter.check_and_update(36, now, now));
        // Large jump >= 64 resets window
        assert!(filter.check_and_update(200, now, now));
        assert!(!filter.check_and_update(136, now, now));
        assert!(filter.check_and_update(137, now, now));
    }

    #[test]
    fn clock_drift_rejection() {
        let mut filter = ReplayFilter::new(1_000);
        let now = 10_000u64;

        assert!(filter.check_and_update(1, now - 1_000, now));
        assert!(filter.check_and_update(2, now + 1_000, now));
        assert!(!filter.check_and_update(3, now - 1_001, now));
        assert!(!filter.check_and_update(4, now + 1_001, now));
        // Rejected packets must not have advanced last_seq
        assert_eq!(filter.last_seq(), 2);
    }

    #[test]
    fn stress_test_1000_random_out_of_order_and_duplicate_injections() {
        let mut filter = ReplayFilter::new(10_000);
        let mut rng = StdRng::seed_from_u64(0x484E_2026);
        let mut seen = HashSet::<u64>::new();
        let mut max_seq = 0u64;
        let now = 1_700_000_000_000u64;

        let mut accepted_count = 0usize;
        let mut rejected_count = 0usize;

        // 1,200 mixed injections: forward jumps, in-window reorders, duplicates, and old replays
        for step in 0..1_200u64 {
            let seq = match rng.gen_range(0..4) {
                // Advance frontier
                0 => max_seq + rng.gen_range(1..=10),
                // In-window out-of-order
                1 => max_seq.saturating_sub(rng.gen_range(0..64)),
                // Guaranteed duplicate of previously accepted sequence
                2 if !seen.is_empty() => {
                    let idx = rng.gen_range(0..seen.len());
                    *seen.iter().nth(idx).unwrap()
                }
                // Stale out-of-window replay or small progression
                _ => {
                    if max_seq >= 70 && step % 2 == 0 {
                        max_seq - rng.gen_range(64..=70)
                    } else {
                        max_seq + 1
                    }
                }
            };

            let expected = if seq > max_seq {
                true
            } else {
                let diff = max_seq - seq;
                diff < 64 && !seen.contains(&seq)
            };

            let actual = filter.check_and_update(seq, now, now);
            assert_eq!(
                actual, expected,
                "mismatch at step={step}, seq={seq}, max_seq={max_seq}"
            );

            if actual {
                accepted_count += 1;
                seen.insert(seq);
                if seq > max_seq {
                    max_seq = seq;
                }
            } else {
                rejected_count += 1;
            }
        }

        assert!(accepted_count > 100);
        assert!(rejected_count > 100);
    }
}
