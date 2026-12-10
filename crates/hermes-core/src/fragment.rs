//! Semantic-aware fragmentation and ISFR-inspired prefix-ordered partial reassembly.
//!
//! Inspired by ISFR (*arXiv:2604.00595*, Zhan et al., 2026), where neural encoders trained with
//! nested dropout concentrate >80% of semantic utility into leading feature channels:
//! - Small payloads (`<= max_fragment_payload`) bypass fragmentation completely (zero overhead).
//! - Large payloads are split into individually AEAD-encrypted, replay-protected UDP fragments.
//! - Under lossy channels, `DeliveryPolicy::PrefixPartial` allows delivering a partially received
//!   `LatentTensor` once its leading contiguous prefix meets `min_prefix_ratio` and the assembly
//!   deadline elapses, zero-filling missing trailing dimensions rather than stalling on HOL loss.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use bytes::{BufMut, Bytes, BytesMut};

use crate::error::{HermesError, HermesResult};
use crate::fec::{rs_recover_data, FecParityHeader};
use crate::packet::{
    PacketHeader, SemanticPacket, SemanticPayload, FLAG_CRITICAL_CONTROL, FLAG_FEC_PARITY,
    FLAG_FRAGMENTED,
};

/// Size of the per-fragment metadata prefix placed inside the AEAD-encrypted body (`16` bytes).
pub const FRAGMENT_HEADER_LEN: usize = 16;
/// Maximum allowed number of fragments per semantic message (prevents memory exhaustion).
pub const MAX_FRAGMENTS_PER_MESSAGE: u16 = 4096;
/// Default maximum single-datagram payload bytes before fragmentation kicks in (WAN MTU-safe).
pub const DEFAULT_MAX_FRAGMENT_PAYLOAD: usize = 1200;

/// Policy governing how fragmented semantic messages are delivered under packet loss.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DeliveryPolicy {
    /// Require 100% of fragments to arrive before delivering (drops message on timeout).
    CompleteOnly {
        /// Maximum time to wait for all fragments before evicting the incomplete message.
        assembly_timeout: Duration,
    },
    /// ISFR-inspired prefix-ordered partial delivery for non-critical `LatentTensor` payloads:
    /// if the assembly deadline expires and at least `min_prefix_ratio` (`0.0..=1.0`) of leading
    /// contiguous fragments arrived, deliver the prefix with missing trailing bytes zero-filled.
    /// Critical control frames (`FLAG_CRITICAL_CONTROL`) always enforce complete delivery.
    PrefixPartial {
        /// Minimum ratio (`0.0..=1.0`) of leading contiguous fragments required for partial delivery.
        min_prefix_ratio: f32,
        /// Deadline after receiving the first fragment before flushing partial delivery.
        assembly_timeout: Duration,
    },
}

impl Default for DeliveryPolicy {
    fn default() -> Self {
        Self::CompleteOnly {
            assembly_timeout: Duration::from_millis(200),
        }
    }
}

/// Compact 16-byte big-endian fragment header encrypted inside each `FLAG_FRAGMENTED` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentHeader {
    /// Per-sender unique message identifier grouping fragments of one semantic packet.
    pub msg_id: u32,
    /// Zero-based index of this fragment (`0..frag_total`).
    pub frag_idx: u16,
    /// Total number of fragments comprising the complete serialized payload.
    pub frag_total: u16,
    /// Total uncompressed byte length of the serialized [`SemanticPayload`].
    pub total_payload_len: u32,
    /// Exact byte offset where this fragment's bytes begin in the reassembly buffer.
    pub frag_offset: u32,
}

impl FragmentHeader {
    /// Encodes the fragment header + slice chunk into an owned [`Bytes`] buffer ready for AEAD.
    pub fn encode_chunk(&self, chunk: &[u8]) -> Bytes {
        let mut buf = BytesMut::with_capacity(FRAGMENT_HEADER_LEN + chunk.len());
        buf.put_u32(self.msg_id);
        buf.put_u16(self.frag_idx);
        buf.put_u16(self.frag_total);
        buf.put_u32(self.total_payload_len);
        buf.put_u32(self.frag_offset);
        buf.put_slice(chunk);
        buf.freeze()
    }

    /// Decodes a fragment header and zero-copy chunk slice from a decrypted fragment body.
    pub fn decode_chunk(body: Bytes) -> HermesResult<(Self, Bytes)> {
        if body.len() < FRAGMENT_HEADER_LEN {
            return Err(HermesError::BufferTooShort {
                expected: FRAGMENT_HEADER_LEN,
                actual: body.len(),
            });
        }
        let msg_id = u32::from_be_bytes(body[0..4].try_into().expect("4 bytes"));
        let frag_idx = u16::from_be_bytes(body[4..6].try_into().expect("2 bytes"));
        let frag_total = u16::from_be_bytes(body[6..8].try_into().expect("2 bytes"));
        let total_payload_len = u32::from_be_bytes(body[8..12].try_into().expect("4 bytes"));
        let frag_offset = u32::from_be_bytes(body[12..16].try_into().expect("4 bytes"));

        if frag_total == 0 || frag_total > MAX_FRAGMENTS_PER_MESSAGE {
            return Err(HermesError::MalformedPacket(format!(
                "invalid frag_total={frag_total} (must be 1..={MAX_FRAGMENTS_PER_MESSAGE})"
            )));
        }
        if frag_idx >= frag_total {
            return Err(HermesError::MalformedPacket(format!(
                "frag_idx={frag_idx} out of bounds for frag_total={frag_total}"
            )));
        }

        let chunk = body.slice(FRAGMENT_HEADER_LEN..);
        let end_offset = (frag_offset as usize)
            .checked_add(chunk.len())
            .ok_or_else(|| HermesError::MalformedPacket("fragment offset overflow".to_string()))?;
        if end_offset > total_payload_len as usize {
            return Err(HermesError::MalformedPacket(format!(
                "fragment slice [{frag_offset}..{end_offset}] exceeds total_payload_len={total_payload_len}"
            )));
        }

        Ok((
            Self {
                msg_id,
                frag_idx,
                frag_total,
                total_payload_len,
                frag_offset,
            },
            chunk,
        ))
    }
}

/// Splits a serialized payload into encrypted-body-ready fragment chunks if it exceeds
/// `max_fragment_payload`.
pub fn split_payload_into_fragments(
    msg_id: u32,
    payload: &[u8],
    max_fragment_payload: usize,
) -> HermesResult<Vec<Bytes>> {
    let chunk_size = max_fragment_payload.saturating_sub(FRAGMENT_HEADER_LEN).max(64);
    let total_len = u32::try_from(payload.len()).map_err(|_| {
        HermesError::MalformedPacket("payload exceeds u32::MAX bytes for fragmentation".to_string())
    })?;

    let frag_count = payload.len().div_ceil(chunk_size).max(1);
    let frag_total = u16::try_from(frag_count).map_err(|_| {
        HermesError::MalformedPacket(format!(
            "fragment count {frag_count} exceeds u16::MAX"
        ))
    })?;
    if frag_total > MAX_FRAGMENTS_PER_MESSAGE {
        return Err(HermesError::MalformedPacket(format!(
            "fragment count {frag_total} exceeds MAX_FRAGMENTS_PER_MESSAGE ({MAX_FRAGMENTS_PER_MESSAGE})"
        )));
    }

    let mut out = Vec::with_capacity(frag_count);
    for (idx, chunk) in payload.chunks(chunk_size).enumerate() {
        let header = FragmentHeader {
            msg_id,
            frag_idx: idx as u16,
            frag_total,
            total_payload_len: total_len,
            frag_offset: (idx * chunk_size) as u32,
        };
        out.push(header.encode_chunk(chunk));
    }
    Ok(out)
}

/// Outcome of reassembling a fragmented [`SemanticPacket`], including partial-delivery and FEC telemetry.
#[derive(Debug, Clone)]
pub struct ReassembledPacket {
    /// Reconstructed semantic packet (complete or zero-filled tail when `is_partial` is `true`).
    pub packet: SemanticPacket,
    /// Total number of distinct fragments available for this message (received + FEC recovered).
    pub received_fragments: u16,
    /// Total number of fragments originally transmitted.
    pub total_fragments: u16,
    /// Length of the contiguous leading fragment prefix (`0..k`) intact at delivery time.
    pub contiguous_prefix_fragments: u16,
    /// Number of missing prefix fragments reconstructed via Prefix UEP-FEC without retransmission.
    pub fec_recovered_fragments: u16,
    /// `true` if delivered via [`DeliveryPolicy::PrefixPartial`] with missing trailing fragments.
    pub is_partial: bool,
}

struct FecGroupState {
    protected_data_shards: u16,
    parity_shards: Vec<Option<Bytes>>,
    parity_count: u16,
    chunk_size: usize,
}

struct InFlightMessage {
    first_header: PacketHeader,
    frag_total: u16,
    received_count: u16,
    received_flags: Vec<bool>,
    buffer: Vec<u8>,
    created_at: Instant,
    fec: Option<FecGroupState>,
    fec_recovered_fragments: u16,
}

impl InFlightMessage {
    fn contiguous_prefix_len(&self) -> u16 {
        self.received_flags
            .iter()
            .take_while(|&&present| present)
            .count() as u16
    }

    /// Attempts systematic GF(2⁸) Reed-Solomon recovery over the protected leading prefix `0..k`.
    fn try_fec_recover(&mut self) -> HermesResult<u16> {
        let Some(fec) = self.fec.as_ref() else {
            return Ok(0);
        };
        let k = fec.protected_data_shards as usize;
        let present_data = self.received_flags[..k].iter().filter(|&&b| b).count();
        if present_data == k {
            // Protected prefix is already completely intact; free parity storage early.
            self.fec = None;
            return Ok(0);
        }
        if present_data + (fec.parity_count as usize) < k {
            return Ok(0);
        }

        let chunk_size = fec.chunk_size;
        let total_len = self.buffer.len();
        let mut data_shards: Vec<Option<Vec<u8>>> = Vec::with_capacity(k);
        for d in 0..k {
            if self.received_flags[d] {
                let start = d * chunk_size;
                let end = (start + chunk_size).min(total_len);
                let mut padded = vec![0u8; chunk_size];
                let slice = &self.buffer[start..end];
                padded[..slice.len()].copy_from_slice(slice);
                data_shards.push(Some(padded));
            } else {
                data_shards.push(None);
            }
        }

        let parity_refs: Vec<(usize, &[u8])> = fec
            .parity_shards
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| slot.as_deref().map(|bytes| (idx, bytes)))
            .collect();

        let recovered_count = rs_recover_data(&mut data_shards, &parity_refs, chunk_size)?;
        let mut newly_written = 0u16;
        for (d, shard_opt) in data_shards.into_iter().enumerate() {
            if !self.received_flags[d] {
                let shard = shard_opt.expect("recovered by RS");
                let start = d * chunk_size;
                let end = (start + chunk_size).min(total_len);
                let valid_len = end - start;
                self.buffer[start..end].copy_from_slice(&shard[..valid_len]);
                self.received_flags[d] = true;
                self.received_count += 1;
                self.fec_recovered_fragments += 1;
                newly_written += 1;
            }
        }
        debug_assert_eq!(newly_written as usize, recovered_count);
        self.fec = None;
        Ok(newly_written)
    }
}

/// Per-peer bounded fragment reassembly table supporting complete, ISFR prefix-partial,
/// and Prefix UEP-FEC erasure-recovered delivery.
pub struct ReassemblyBuffer {
    policy: DeliveryPolicy,
    max_inflight: usize,
    inflight: HashMap<u32, InFlightMessage>,
}

impl ReassemblyBuffer {
    /// Creates a new bounded reassembly table with the given [`DeliveryPolicy`].
    pub fn new(policy: DeliveryPolicy, max_inflight: usize) -> Self {
        Self {
            policy,
            max_inflight: max_inflight.max(8),
            inflight: HashMap::new(),
        }
    }

    /// Returns the number of currently tracked incomplete messages.
    pub fn inflight_len(&self) -> usize {
        self.inflight.len()
    }

    fn evict_if_full(&mut self, msg_id: u32) {
        if !self.inflight.contains_key(&msg_id) && self.inflight.len() >= self.max_inflight {
            if let Some((&oldest_id, _)) = self
                .inflight
                .iter()
                .min_by_key(|(_, entry)| entry.created_at)
            {
                self.inflight.remove(&oldest_id);
            }
        }
    }

    fn finalize_if_complete(&mut self, msg_id: u32) -> HermesResult<Option<ReassembledPacket>> {
        let is_complete = self
            .inflight
            .get(&msg_id)
            .is_some_and(|entry| entry.received_count == entry.frag_total);
        if !is_complete {
            return Ok(None);
        }

        let completed = self.inflight.remove(&msg_id).expect("present");
        let payload = SemanticPayload::decode(Bytes::from(completed.buffer))?;
        let mut header = completed.first_header;
        // Strip internal wire-framing bits before handing the reassembled packet upstream.
        header.flags &= !(FLAG_FRAGMENTED | FLAG_FEC_PARITY);
        Ok(Some(ReassembledPacket {
            packet: SemanticPacket { header, payload },
            received_fragments: completed.received_count,
            total_fragments: completed.frag_total,
            contiguous_prefix_fragments: completed.frag_total,
            fec_recovered_fragments: completed.fec_recovered_fragments,
            is_partial: false,
        }))
    }

    /// Inserts an authenticated, decrypted data fragment into the reassembly table.
    ///
    /// Returns `Ok(Some(ReassembledPacket))` immediately once all `frag_total` fragments are
    /// available (either received directly or reconstructed via Prefix UEP-FEC).
    pub fn insert(
        &mut self,
        wire_header: &PacketHeader,
        frag_body: Bytes,
        now: Instant,
    ) -> HermesResult<Option<ReassembledPacket>> {
        let (fh, chunk) = FragmentHeader::decode_chunk(frag_body)?;
        let total_len = fh.total_payload_len as usize;

        self.evict_if_full(fh.msg_id);

        let entry = self.inflight.entry(fh.msg_id).or_insert_with(|| InFlightMessage {
            first_header: wire_header.clone(),
            frag_total: fh.frag_total,
            received_count: 0,
            received_flags: vec![false; fh.frag_total as usize],
            buffer: vec![0u8; total_len],
            created_at: now,
            fec: None,
            fec_recovered_fragments: 0,
        });

        // Consistency check against conflicting metadata for the same msg_id
        if entry.frag_total != fh.frag_total || entry.buffer.len() != total_len {
            return Err(HermesError::MalformedPacket(format!(
                "inconsistent fragment metadata for msg_id={}",
                fh.msg_id
            )));
        }

        let idx = fh.frag_idx as usize;
        if !entry.received_flags[idx] {
            let start = fh.frag_offset as usize;
            let end = start + chunk.len();
            entry.buffer[start..end].copy_from_slice(&chunk);
            entry.received_flags[idx] = true;
            entry.received_count += 1;
        }

        if entry.fec.is_some() {
            entry.try_fec_recover()?;
        }

        self.finalize_if_complete(fh.msg_id)
    }

    /// Inserts an authenticated, decrypted `FLAG_FEC_PARITY` Reed-Solomon shard into the
    /// reassembly table and immediately attempts prefix erasure recovery when enough shards exist.
    pub fn insert_fec_parity(
        &mut self,
        wire_header: &PacketHeader,
        parity_body: Bytes,
        now: Instant,
    ) -> HermesResult<Option<ReassembledPacket>> {
        let (ph, shard) = FecParityHeader::decode_shard(parity_body)?;
        let total_len = ph.total_payload_len as usize;
        let chunk_size = shard.len();

        self.evict_if_full(ph.msg_id);

        let entry = self.inflight.entry(ph.msg_id).or_insert_with(|| InFlightMessage {
            first_header: wire_header.clone(),
            frag_total: ph.frag_total,
            received_count: 0,
            received_flags: vec![false; ph.frag_total as usize],
            buffer: vec![0u8; total_len],
            created_at: now,
            fec: None,
            fec_recovered_fragments: 0,
        });

        if entry.frag_total != ph.frag_total || entry.buffer.len() != total_len {
            return Err(HermesError::MalformedPacket(format!(
                "inconsistent FEC parity metadata for msg_id={}",
                ph.msg_id
            )));
        }

        let k = ph.protected_data_shards as usize;
        // If protected prefix is already completely received, no parity work is needed.
        if entry.received_flags[..k].iter().all(|&present| present) {
            return self.finalize_if_complete(ph.msg_id);
        }

        let fec = entry.fec.get_or_insert_with(|| FecGroupState {
            protected_data_shards: ph.protected_data_shards,
            parity_shards: vec![None; ph.parity_shards as usize],
            parity_count: 0,
            chunk_size,
        });

        if fec.protected_data_shards != ph.protected_data_shards
            || fec.parity_shards.len() != ph.parity_shards as usize
            || fec.chunk_size != chunk_size
        {
            return Err(HermesError::MalformedPacket(format!(
                "conflicting FEC parameters for msg_id={}",
                ph.msg_id
            )));
        }

        let p_idx = ph.parity_idx as usize;
        if fec.parity_shards[p_idx].is_none() {
            fec.parity_shards[p_idx] = Some(shard);
            fec.parity_count += 1;
        }

        entry.try_fec_recover()?;
        self.finalize_if_complete(ph.msg_id)
    }

    /// Expires timed-out incomplete messages. Under [`DeliveryPolicy::PrefixPartial`], non-critical
    /// `LatentTensor` messages whose leading contiguous prefix meets `min_prefix_ratio` are
    /// delivered with missing trailing bytes zero-filled instead of discarded.
    pub fn flush_expired(&mut self, now: Instant) -> Vec<ReassembledPacket> {
        let timeout = match self.policy {
            DeliveryPolicy::CompleteOnly { assembly_timeout }
            | DeliveryPolicy::PrefixPartial {
                assembly_timeout, ..
            } => assembly_timeout,
        };

        let expired_ids: Vec<u32> = self
            .inflight
            .iter()
            .filter(|(_, entry)| now.duration_since(entry.created_at) >= timeout)
            .map(|(&id, _)| id)
            .collect();

        let mut delivered = Vec::new();
        for id in expired_ids {
            let Some(entry) = self.inflight.remove(&id) else {
                continue;
            };
            let is_critical = (entry.first_header.flags & FLAG_CRITICAL_CONTROL) != 0;
            if is_critical {
                continue;
            }

            if let DeliveryPolicy::PrefixPartial {
                min_prefix_ratio, ..
            } = self.policy
            {
                let prefix_len = entry.contiguous_prefix_len();
                let ratio = (prefix_len as f32) / (entry.frag_total as f32);
                if prefix_len >= 1 && ratio >= min_prefix_ratio {
                    // Attempt decoding the buffer (leading fragment 0 contains the 14-byte
                    // LatentTensor header; missing trailing fragments remain zero-filled).
                    if let Ok(payload @ SemanticPayload::LatentTensor { .. }) =
                        SemanticPayload::decode(Bytes::from(entry.buffer))
                    {
                        let mut header = entry.first_header;
                        header.flags &= !(FLAG_FRAGMENTED | FLAG_FEC_PARITY);
                        delivered.push(ReassembledPacket {
                            packet: SemanticPacket { header, payload },
                            received_fragments: entry.received_count,
                            total_fragments: entry.frag_total,
                            contiguous_prefix_fragments: prefix_len,
                            fec_recovered_fragments: entry.fec_recovered_fragments,
                            is_partial: true,
                        });
                    }
                }
            }
        }
        delivered
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet::{DTYPE_FP32, FLAG_FRAGMENTED};

    #[test]
    fn full_fragment_split_and_out_of_order_reassembly() {
        let raw_tensor: Vec<u8> = (0..1024u32)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let payload = SemanticPayload::LatentTensor {
            dims: [1, 1024, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(raw_tensor.clone()),
        };
        let encoded = payload.encode().expect("encode");
        let frags = split_payload_into_fragments(7, &encoded, 512).expect("split");
        assert!(frags.len() >= 8);

        let hdr = PacketHeader::new(FLAG_FRAGMENTED, 101, 1, 1_700_000_000_000, [0xAA; 32]);
        let mut reasm = ReassemblyBuffer::new(DeliveryPolicy::default(), 32);
        let now = Instant::now();

        // Deliver in reverse order to verify out-of-order reassembly
        let mut result = None;
        for frag in frags.into_iter().rev() {
            result = reasm.insert(&hdr, frag, now).expect("insert");
        }

        let delivered = result.expect("completed");
        assert!(!delivered.is_partial);
        assert_eq!(delivered.received_fragments, delivered.total_fragments);
        assert_eq!(delivered.packet.payload, payload);
        assert_eq!(reasm.inflight_len(), 0);
    }

    #[test]
    fn isfr_prefix_partial_delivery_recovers_leading_features_under_tail_loss() {
        // 8 channels × 64 FP32 = 2048 bytes tensor
        let raw_tensor: Vec<u8> = (0..512u32)
            .flat_map(|i| ((i + 1) as f32).to_le_bytes())
            .collect();
        let payload = SemanticPayload::LatentTensor {
            dims: [8, 64, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(raw_tensor.clone()),
        };
        let encoded = payload.encode().expect("encode");
        let frags = split_payload_into_fragments(99, &encoded, 300).expect("split");
        let total = frags.len();
        assert!(total >= 6);

        let hdr = PacketHeader::new(FLAG_FRAGMENTED, 101, 1, 1_700_000_000_000, [0xBB; 32]);
        let mut reasm = ReassemblyBuffer::new(
            DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.5,
                assembly_timeout: Duration::from_millis(50),
            },
            16,
        );
        let t0 = Instant::now();

        // Drop the last 2 trailing fragments (simulating harsh WAN tail packet loss)
        for frag in frags.into_iter().take(total - 2) {
            assert!(reasm.insert(&hdr, frag, t0).expect("insert").is_none());
        }

        // Before deadline: nothing delivered yet
        assert!(reasm.flush_expired(t0 + Duration::from_millis(10)).is_empty());

        // After deadline: leading prefix delivered intact, missing tail zero-filled!
        let expired = reasm.flush_expired(t0 + Duration::from_millis(60));
        assert_eq!(expired.len(), 1);
        let delivered = &expired[0];
        assert!(delivered.is_partial);
        assert_eq!(delivered.contiguous_prefix_fragments as usize, total - 2);

        let SemanticPayload::LatentTensor {
            dims,
            dtype,
            raw_bytes,
        } = &delivered.packet.payload
        else {
            panic!("expected LatentTensor");
        };
        assert_eq!(*dims, [8, 64, 0, 0]);
        assert_eq!(*dtype, DTYPE_FP32);
        assert_eq!(raw_bytes.len(), raw_tensor.len());
        // Leading prefix bytes match bit-for-bit; missing tail bytes are zero-filled
        assert_eq!(&raw_bytes[..512], &raw_tensor[..512]);
        assert!(raw_bytes[raw_bytes.len() - 64..].iter().all(|&b| b == 0));
    }

    #[test]
    fn critical_control_frame_never_partially_delivered() {
        let payload = SemanticPayload::LatentTensor {
            dims: [1, 256, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(vec![1u8; 1024]),
        };
        let encoded = payload.encode().expect("encode");
        let frags = split_payload_into_fragments(5, &encoded, 300).expect("split");
        let total = frags.len();

        let hdr = PacketHeader::new(
            FLAG_FRAGMENTED | FLAG_CRITICAL_CONTROL,
            101,
            1,
            1_700_000_000_000,
            [0xCC; 32],
        );
        let mut reasm = ReassemblyBuffer::new(
            DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.25,
                assembly_timeout: Duration::from_millis(20),
            },
            16,
        );
        let t0 = Instant::now();
        for frag in frags.into_iter().take(total - 1) {
            let _ = reasm.insert(&hdr, frag, t0).expect("insert");
        }
        assert!(reasm.flush_expired(t0 + Duration::from_millis(30)).is_empty());
    }

    #[test]
    fn prefix_uep_fec_recovers_dropped_fragment_zero_and_delivers_with_tail_loss() {
        use crate::fec::{generate_prefix_fec_shards, FecConfig};
        use crate::packet::FLAG_FEC_PARITY;

        let raw_tensor: Vec<u8> = (1..=512u32)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let payload = SemanticPayload::LatentTensor {
            dims: [8, 64, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(raw_tensor.clone()),
        };
        let encoded = payload.encode().expect("encode");
        let frags = split_payload_into_fragments(77, &encoded, 300).expect("split");
        let parities =
            generate_prefix_fec_shards(77, &encoded, 300, FecConfig::new(0.5, 0.5)).expect("fec");
        assert!(frags.len() >= 8);
        assert!(parities.len() >= 2);

        let hdr = PacketHeader::new(FLAG_FRAGMENTED, 101, 1, 1_700_000_000_000, [0xDD; 32]);
        let fec_hdr = PacketHeader::new(FLAG_FEC_PARITY, 101, 2, 1_700_000_000_000, [0xDD; 32]);
        let mut reasm = ReassemblyBuffer::new(
            DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.5,
                assembly_timeout: Duration::from_millis(40),
            },
            16,
        );
        let t0 = Instant::now();

        // Drop leading fragments 0 and 1 AND the final tail fragment!
        for (idx, frag) in frags.iter().enumerate() {
            if idx == 0 || idx == 1 || idx == frags.len() - 1 {
                continue;
            }
            assert!(reasm.insert(&hdr, frag.clone(), t0).expect("insert").is_none());
        }
        // Deliver parity shards -> should reconstruct fragments 0 and 1 without retransmission!
        for p in &parities {
            assert!(reasm
                .insert_fec_parity(&fec_hdr, p.clone(), t0)
                .expect("parity")
                .is_none());
        }

        // After deadline, PrefixPartial delivers the recovered leading prefix cleanly!
        let delivered = reasm.flush_expired(t0 + Duration::from_millis(50));
        assert_eq!(delivered.len(), 1);
        let item = &delivered[0];
        assert!(item.is_partial);
        assert_eq!(item.fec_recovered_fragments, 2);
        assert_eq!(item.contiguous_prefix_fragments as usize, frags.len() - 1);

        let SemanticPayload::LatentTensor { raw_bytes, .. } = &item.packet.payload else {
            panic!("expected LatentTensor");
        };
        assert_eq!(&raw_bytes[..1024], &raw_tensor[..1024]);
    }
}
