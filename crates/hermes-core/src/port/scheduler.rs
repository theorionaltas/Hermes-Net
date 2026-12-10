//! Pre-encryption outbound request scheduler backing [`super::driver::PortDriver`].
//!
//! Decouples queue policy (`Fifo` vs. `FreshnessLatestPerTask`) from cryptographic sealing and
//! network I/O so stale state updates can be overwritten **before** `send_seq` allocation,
//! avoiding both wasted AEAD CPU and false sequence-number loss gaps on the receiver.

use std::collections::{HashMap, VecDeque};

use crate::aois::OutboundQueuePolicy;
use crate::packet::FLAG_CRITICAL_CONTROL;
use crate::port::{OutboundRequest, SendTarget};

/// Result of scheduling an outbound request into [`OutboundScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct EnqueueOutcome {
    /// `true` if an older queued non-critical update for the same `(target, task_id)` was overwritten.
    pub(super) superseded_stale: bool,
}

/// Bounded pre-encryption scheduler managing both pre-handshake waiting requests and
/// writer-backpressure staging queues.
pub(super) struct OutboundScheduler {
    policy: OutboundQueuePolicy,
    max_capacity: usize,
    /// Requests waiting for their target peer(s) to finish initial forward-secret handshake.
    pending_handshake: VecDeque<OutboundRequest>,
    /// High-priority `FLAG_CRITICAL_CONTROL` requests waiting for writer capacity (strict FIFO).
    ready_critical: VecDeque<OutboundRequest>,
    /// Insertion-order ring of `(SendTarget, task_id)` keys awaiting freshness-first dispatch.
    ready_freshness_order: VecDeque<(SendTarget, u32)>,
    /// Latest non-critical payload per `(SendTarget, task_id)` under `FreshnessLatestPerTask`.
    ready_freshness_latest: HashMap<(SendTarget, u32), OutboundRequest>,
    /// Legacy FIFO staging queue used under `OutboundQueuePolicy::Fifo`.
    ready_fifo: VecDeque<OutboundRequest>,
}

impl OutboundScheduler {
    pub(super) fn new(policy: OutboundQueuePolicy, max_capacity: usize) -> Self {
        Self {
            policy,
            max_capacity: max_capacity.max(16),
            pending_handshake: VecDeque::new(),
            ready_critical: VecDeque::new(),
            ready_freshness_order: VecDeque::new(),
            ready_freshness_latest: HashMap::new(),
            ready_fifo: VecDeque::new(),
        }
    }

    #[inline]
    pub(super) fn has_ready(&self) -> bool {
        !self.ready_critical.is_empty()
            || !self.ready_freshness_order.is_empty()
            || !self.ready_fifo.is_empty()
    }

    #[inline]
    pub(super) fn ready_backlog(&self) -> usize {
        self.ready_critical.len() + self.ready_freshness_latest.len() + self.ready_fifo.len()
    }

    /// Queues a request whose target peer(s) have not yet completed handshake.
    pub(super) fn push_pending_handshake(&mut self, req: OutboundRequest) -> EnqueueOutcome {
        let is_critical = (req.flags & FLAG_CRITICAL_CONTROL) != 0;
        if !is_critical && self.policy == OutboundQueuePolicy::FreshnessLatestPerTask {
            if let Some(existing) = self.pending_handshake.iter_mut().find(|q| {
                (q.flags & FLAG_CRITICAL_CONTROL) == 0
                    && q.target == req.target
                    && q.task_id == req.task_id
            }) {
                *existing = req;
                return EnqueueOutcome {
                    superseded_stale: true,
                };
            }
        }
        if self.pending_handshake.len() >= self.max_capacity {
            self.pending_handshake.pop_front();
        }
        self.pending_handshake.push_back(req);
        EnqueueOutcome {
            superseded_stale: false,
        }
    }

    /// Extracts all pre-handshake requests whose targets are now deliverable, preserving
    /// requests for peers whose handshakes are still in flight.
    pub(super) fn drain_deliverable_pending<F>(&mut self, mut can_deliver: F) -> Vec<OutboundRequest>
    where
        F: FnMut(&SendTarget) -> bool,
    {
        let mut ready = Vec::new();
        let count = self.pending_handshake.len();
        for _ in 0..count {
            let Some(req) = self.pending_handshake.pop_front() else {
                break;
            };
            if can_deliver(&req.target) {
                ready.push(req);
            } else {
                self.pending_handshake.push_back(req);
            }
        }
        ready
    }

    /// Enqueues a deliverable request when the outbound writer channel is currently saturated.
    pub(super) fn push_ready(&mut self, req: OutboundRequest) -> EnqueueOutcome {
        let is_critical = (req.flags & FLAG_CRITICAL_CONTROL) != 0;
        match self.policy {
            OutboundQueuePolicy::Fifo => {
                if self.ready_fifo.len() >= self.max_capacity {
                    self.ready_fifo.pop_front();
                }
                self.ready_fifo.push_back(req);
                EnqueueOutcome {
                    superseded_stale: false,
                }
            }
            OutboundQueuePolicy::FreshnessLatestPerTask => {
                if is_critical {
                    if self.ready_critical.len() >= self.max_capacity {
                        self.ready_critical.pop_front();
                    }
                    self.ready_critical.push_back(req);
                    EnqueueOutcome {
                        superseded_stale: false,
                    }
                } else {
                    let key = (req.target, req.task_id);
                    if self.ready_freshness_latest.insert(key, req).is_some() {
                        EnqueueOutcome {
                            superseded_stale: true,
                        }
                    } else {
                        self.ready_freshness_order.push_back(key);
                        EnqueueOutcome {
                            superseded_stale: false,
                        }
                    }
                }
            }
        }
    }

    /// Pops the highest-priority ready request: critical control frames always preempt
    /// non-critical state streams.
    pub(super) fn pop_ready(&mut self) -> Option<OutboundRequest> {
        if let Some(crit) = self.ready_critical.pop_front() {
            return Some(crit);
        }
        while let Some(key) = self.ready_freshness_order.pop_front() {
            if let Some(req) = self.ready_freshness_latest.remove(&key) {
                return Some(req);
            }
        }
        self.ready_fifo.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet::SemanticPayload;

    fn token_req(target: SendTarget, task_id: u32, critical: bool, val: u32) -> OutboundRequest {
        OutboundRequest {
            target,
            task_id,
            flags: if critical { FLAG_CRITICAL_CONTROL } else { 0 },
            payload: SemanticPayload::DiscreteTokens(vec![val]),
        }
    }

    #[test]
    fn freshness_scheduler_preempts_with_critical_and_overwrites_stale_per_task() {
        let mut sched = OutboundScheduler::new(OutboundQueuePolicy::FreshnessLatestPerTask, 16);

        assert!(!sched.push_ready(token_req(SendTarget::Broadcast, 10, false, 1)).superseded_stale);
        assert!(sched.push_ready(token_req(SendTarget::Broadcast, 10, false, 2)).superseded_stale);
        assert!(!sched.push_ready(token_req(SendTarget::Broadcast, 20, false, 100)).superseded_stale);
        assert!(!sched.push_ready(token_req(SendTarget::Broadcast, 10, true, 999)).superseded_stale);
        assert_eq!(sched.ready_backlog(), 3);

        // Critical frame preempts all non-critical state streams.
        let p0 = sched.pop_ready().unwrap();
        assert_eq!(p0.payload, SemanticPayload::DiscreteTokens(vec![999]));

        // Task 10 delivers only its freshest value (2, overwriting 1).
        let p1 = sched.pop_ready().unwrap();
        assert_eq!(p1.payload, SemanticPayload::DiscreteTokens(vec![2]));

        // Task 20 remains isolated and intact.
        let p2 = sched.pop_ready().unwrap();
        assert_eq!(p2.payload, SemanticPayload::DiscreteTokens(vec![100]));
        assert!(sched.pop_ready().is_none());
    }

    #[test]
    fn selective_pending_drain_keeps_unready_peer_unicasts() {
        let mut sched = OutboundScheduler::new(OutboundQueuePolicy::Fifo, 16);
        let peer_a = [0xAA; 32];
        let peer_b = [0xBB; 32];

        sched.push_pending_handshake(token_req(SendTarget::Peer(peer_a), 1, false, 1));
        sched.push_pending_handshake(token_req(SendTarget::Peer(peer_b), 1, false, 2));

        let ready_a = sched.drain_deliverable_pending(|t| *t == SendTarget::Peer(peer_a));
        assert_eq!(ready_a.len(), 1);
        assert_eq!(ready_a[0].payload, SemanticPayload::DiscreteTokens(vec![1]));

        let ready_b = sched.drain_deliverable_pending(|t| *t == SendTarget::Peer(peer_b));
        assert_eq!(ready_b.len(), 1);
        assert_eq!(ready_b[0].payload, SemanticPayload::DiscreteTokens(vec![2]));
    }
}
