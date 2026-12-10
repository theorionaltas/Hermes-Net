//! Pure-Rust GF(2⁸) Systematic Cauchy Reed-Solomon Forward Error Correction (Prefix UEP-FEC).
//!
//! Inspired by **ISFR + SI-UEP** (*arXiv:2604.00595*, Zhan et al., 2026), where leading feature
//! channels concentrate >80% of semantic utility:
//! - Only the leading `protected_prefix_ratio` fragments (`0..k_core`) receive RS parity shards;
//!   trailing fragments carry zero parity overhead.
//! - Every parity shard is transmitted inside an AEAD-encrypted [`crate::FLAG_FEC_PARITY`] frame
//!   via `GuardedPacket<Encrypted>`, maintaining zero plaintext bypass.
//! - Uses a Cauchy generator matrix over GF(2⁸) (primitive polynomial `x^8 + x^4 + x^3 + x^2 + 1`),
//!   guaranteeing MDS invertibility for any `data_shards + parity_shards <= 255` with zero external
//!   dependencies.
//!
//! # Example
//!
//! ```rust
//! use hermes_core::{rs_encode_parity, rs_recover_data};
//!
//! let d0 = vec![1u8, 2, 3, 4];
//! let d1 = vec![5u8, 6, 7, 8];
//! let d2 = vec![9u8, 10, 11, 12];
//! let parities = rs_encode_parity(&[&d0, &d1, &d2], 2, 4).expect("encode");
//!
//! // Simulate dropping shards 0 and 2, then recover zero-RTT using the 2 parity shards.
//! let mut received = vec![None, Some(d1.clone()), None];
//! let p_refs = vec![(0, parities[0].as_ref()), (1, parities[1].as_ref())];
//! assert_eq!(rs_recover_data(&mut received, &p_refs, 4).expect("recover"), 2);
//! assert_eq!(received[0].as_deref(), Some(d0.as_slice()));
//! assert_eq!(received[2].as_deref(), Some(d2.as_slice()));
//! ```

use std::sync::OnceLock;

use bytes::{BufMut, Bytes, BytesMut};

use crate::error::{HermesError, HermesResult};
use crate::fragment::MAX_FRAGMENTS_PER_MESSAGE;

/// Size in bytes of the big-endian [`FecParityHeader`] encrypted inside each `FLAG_FEC_PARITY` frame.
pub const FEC_PARITY_HEADER_LEN: usize = 16;

/// Maximum combined `(protected_data_shards + parity_shards)` supported over GF(2⁸).
pub const MAX_RS_SHARDS: usize = 255;

/// Configuration for ISFR-inspired Prefix Unequal Error Protection (UEP-FEC).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FecConfig {
    /// Fraction of leading fragments protected by Reed-Solomon parity (`0.0..=1.0`, default `0.5`).
    pub protected_prefix_ratio: f32,
    /// Number of parity shards as a fraction of protected data shards (`0.0..=1.0`, default `0.5`).
    pub parity_ratio: f32,
    /// Minimum fragment count before FEC activates (default `2`; single-packet messages bypass FEC).
    pub min_fragments: u16,
}

impl Default for FecConfig {
    fn default() -> Self {
        Self {
            protected_prefix_ratio: 0.5,
            parity_ratio: 0.5,
            min_fragments: 2,
        }
    }
}

impl FecConfig {
    /// Creates a new [`FecConfig`] with clamped ratios (`0.0..=1.0`) and `min_fragments = 2`.
    pub fn new(protected_prefix_ratio: f32, parity_ratio: f32) -> Self {
        Self {
            protected_prefix_ratio: protected_prefix_ratio.clamp(0.0, 1.0),
            parity_ratio: parity_ratio.clamp(0.0, 1.0),
            min_fragments: 2,
        }
    }

    /// Sets the minimum number of message fragments required before generating FEC parity shards.
    pub fn with_min_fragments(mut self, min_fragments: u16) -> Self {
        self.min_fragments = min_fragments.max(2);
        self
    }

    /// Computes `(protected_data_shards, parity_shards)` for a message split into `frag_total` fragments.
    ///
    /// Returns `None` when FEC should be bypassed (single-packet, below `min_fragments`, or zero ratio).
    pub fn shard_plan(&self, frag_total: u16) -> Option<(u16, u16)> {
        if frag_total < self.min_fragments.max(2)
            || self.protected_prefix_ratio <= 0.0
            || self.parity_ratio <= 0.0
        {
            return None;
        }
        let max_data = (MAX_RS_SHARDS - 1) as u16;
        let k_raw = ((frag_total as f32) * self.protected_prefix_ratio.clamp(0.0, 1.0)).ceil() as u16;
        let k = k_raw.clamp(1, frag_total.min(max_data));
        let max_parity = (MAX_RS_SHARDS as u16).saturating_sub(k);
        if max_parity == 0 {
            return None;
        }
        let m_raw = ((k as f32) * self.parity_ratio.clamp(0.0, 1.0)).ceil() as u16;
        let m = m_raw.clamp(1, max_parity);
        Some((k, m))
    }
}

/// Compact 16-byte big-endian header prefixed inside each AEAD-encrypted `FLAG_FEC_PARITY` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FecParityHeader {
    /// Per-sender message identifier matching [`crate::FragmentHeader::msg_id`].
    pub msg_id: u32,
    /// Zero-based index of this parity shard (`0..parity_shards`).
    pub parity_idx: u16,
    /// Total number of parity shards emitted for this message's protected prefix.
    pub parity_shards: u16,
    /// Number of leading data fragments (`0..protected_data_shards`) covered by this RS group.
    pub protected_data_shards: u16,
    /// Total number of data fragments comprising the full semantic message.
    pub frag_total: u16,
    /// Total byte length of the serialized [`crate::SemanticPayload`].
    pub total_payload_len: u32,
}

impl FecParityHeader {
    /// Encodes the 16-byte header followed by parity shard bytes into an owned [`Bytes`] buffer.
    pub fn encode_shard(&self, shard: &[u8]) -> Bytes {
        let mut buf = BytesMut::with_capacity(FEC_PARITY_HEADER_LEN + shard.len());
        buf.put_u32(self.msg_id);
        buf.put_u16(self.parity_idx);
        buf.put_u16(self.parity_shards);
        buf.put_u16(self.protected_data_shards);
        buf.put_u16(self.frag_total);
        buf.put_u32(self.total_payload_len);
        buf.put_slice(shard);
        buf.freeze()
    }

    /// Decodes and validates an [`FecParityHeader`] + zero-copy parity shard slice from decrypted bytes.
    pub fn decode_shard(body: Bytes) -> HermesResult<(Self, Bytes)> {
        if body.len() < FEC_PARITY_HEADER_LEN {
            return Err(HermesError::BufferTooShort {
                expected: FEC_PARITY_HEADER_LEN,
                actual: body.len(),
            });
        }

        let msg_id = u32::from_be_bytes(body[0..4].try_into().expect("4 bytes"));
        let parity_idx = u16::from_be_bytes(body[4..6].try_into().expect("2 bytes"));
        let parity_shards = u16::from_be_bytes(body[6..8].try_into().expect("2 bytes"));
        let protected_data_shards = u16::from_be_bytes(body[8..10].try_into().expect("2 bytes"));
        let frag_total = u16::from_be_bytes(body[10..12].try_into().expect("2 bytes"));
        let total_payload_len = u32::from_be_bytes(body[12..16].try_into().expect("4 bytes"));

        if frag_total == 0 || frag_total > MAX_FRAGMENTS_PER_MESSAGE {
            return Err(HermesError::MalformedPacket(format!(
                "FEC invalid frag_total={frag_total}"
            )));
        }
        if protected_data_shards == 0 || protected_data_shards > frag_total {
            return Err(HermesError::MalformedPacket(format!(
                "FEC invalid protected_data_shards={protected_data_shards} for frag_total={frag_total}"
            )));
        }
        if parity_shards == 0 || parity_idx >= parity_shards {
            return Err(HermesError::MalformedPacket(format!(
                "FEC invalid parity_idx={parity_idx} for parity_shards={parity_shards}"
            )));
        }
        if (protected_data_shards as usize) + (parity_shards as usize) > MAX_RS_SHARDS {
            return Err(HermesError::FecError(format!(
                "FEC shard count {} exceeds GF(2^8) maximum {MAX_RS_SHARDS}",
                (protected_data_shards as usize) + (parity_shards as usize)
            )));
        }

        let shard = body.slice(FEC_PARITY_HEADER_LEN..);
        if shard.is_empty() {
            return Err(HermesError::MalformedPacket(
                "FEC parity shard cannot be empty".to_string(),
            ));
        }

        let chunk_size = shard.len();
        let min_total = ((frag_total as usize).saturating_sub(1)).saturating_mul(chunk_size);
        let max_total = (frag_total as usize).saturating_mul(chunk_size);
        let total = total_payload_len as usize;
        if total == 0 || total <= min_total || total > max_total {
            return Err(HermesError::MalformedPacket(format!(
                "FEC chunk_size={chunk_size} incompatible with frag_total={frag_total}, total_payload_len={total_payload_len}"
            )));
        }

        Ok((
            Self {
                msg_id,
                parity_idx,
                parity_shards,
                protected_data_shards,
                frag_total,
                total_payload_len,
            },
            shard,
        ))
    }
}

struct GfTables {
    exp: [u8; 512],
    log: [u8; 256],
}

fn gf_tables() -> &'static GfTables {
    static TABLES: OnceLock<GfTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x: u16 = 1;
        for (i, slot) in exp.iter_mut().enumerate().take(255) {
            *slot = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if (x & 0x100) != 0 {
                x ^= 0x11D;
            }
        }
        for i in 255..512usize {
            exp[i] = exp[i - 255];
        }
        GfTables { exp, log }
    })
}

#[inline]
fn gf_mul(a: u8, b: u8, t: &GfTables) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        t.exp[t.log[a as usize] as usize + t.log[b as usize] as usize]
    }
}

#[inline]
fn gf_inv(a: u8, t: &GfTables) -> u8 {
    debug_assert!(a != 0, "cannot invert zero in GF(2^8)");
    t.exp[255 - t.log[a as usize] as usize]
}

/// Cauchy encoding coefficient `M[p, d] = 1 / ((k + p) ^ d)` over GF(2⁸).
#[inline]
fn cauchy_coeff(data_count: usize, parity_idx: usize, data_idx: usize, t: &GfTables) -> u8 {
    let x = (data_count + parity_idx) as u8;
    let y = data_idx as u8;
    gf_inv(x ^ y, t)
}

#[inline]
fn gf_mul_add_slice(dst: &mut [u8], src: &[u8], coeff: u8, t: &GfTables) {
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d ^= s;
        }
        return;
    }
    let log_c = t.log[coeff as usize] as usize;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        if s != 0 {
            *d ^= t.exp[log_c + t.log[s as usize] as usize];
        }
    }
}

/// Generates `parity_count` systematic Cauchy Reed-Solomon parity shards of length `shard_len`
/// over the given `data_shards` (slices shorter than `shard_len` are logically zero-padded).
pub fn rs_encode_parity(
    data_shards: &[&[u8]],
    parity_count: usize,
    shard_len: usize,
) -> HermesResult<Vec<Bytes>> {
    let k = data_shards.len();
    if k == 0 || parity_count == 0 {
        return Err(HermesError::FecError(
            "data_shards and parity_count must both be > 0".to_string(),
        ));
    }
    if k + parity_count > MAX_RS_SHARDS {
        return Err(HermesError::FecError(format!(
            "total shards {} exceeds GF(2^8) maximum {MAX_RS_SHARDS}",
            k + parity_count
        )));
    }
    for (idx, shard) in data_shards.iter().enumerate() {
        if shard.len() > shard_len {
            return Err(HermesError::FecError(format!(
                "data shard {idx} length {} exceeds shard_len {shard_len}",
                shard.len()
            )));
        }
    }

    let t = gf_tables();
    let mut parities = Vec::with_capacity(parity_count);
    for p in 0..parity_count {
        let mut out = vec![0u8; shard_len];
        for (d, &src) in data_shards.iter().enumerate() {
            let coeff = cauchy_coeff(k, p, d, t);
            gf_mul_add_slice(&mut out[..src.len()], src, coeff, t);
        }
        parities.push(Bytes::from(out));
    }
    Ok(parities)
}

/// Recovers missing shards in `data_shards` (`0..k`) using available `(parity_idx, parity_bytes)`
/// entries, returning the number of recovered data shards.
///
/// Every present data shard and parity shard must have length `shard_len`.
pub fn rs_recover_data(
    data_shards: &mut [Option<Vec<u8>>],
    parity_shards: &[(usize, &[u8])],
    shard_len: usize,
) -> HermesResult<usize> {
    let k = data_shards.len();
    if k == 0 || k >= MAX_RS_SHARDS {
        return Err(HermesError::FecError(format!(
            "invalid data shard count {k} for RS recovery"
        )));
    }

    let missing_indices: Vec<usize> = data_shards
        .iter()
        .enumerate()
        .filter_map(|(i, s)| if s.is_none() { Some(i) } else { None })
        .collect();
    if missing_indices.is_empty() {
        return Ok(0);
    }

    let present_data: Vec<usize> = data_shards
        .iter()
        .enumerate()
        .filter_map(|(i, s)| if s.is_some() { Some(i) } else { None })
        .collect();

    if present_data.len() + parity_shards.len() < k {
        return Err(HermesError::FecError(format!(
            "insufficient shards for RS recovery: have {} data + {} parity, need {k}",
            present_data.len(),
            parity_shards.len()
        )));
    }

    let t = gf_tables();
    let needed_parities = k - present_data.len();
    let chosen_parities = &parity_shards[..needed_parities];

    // Validate uniform shard length and construct k x k submatrix A (present data + chosen parity rows).
    let mut matrix = vec![0u8; k * k];
    let mut row_ptrs: Vec<&[u8]> = Vec::with_capacity(k);

    for (row, &d_idx) in present_data.iter().enumerate() {
        let slice = data_shards[d_idx].as_deref().expect("present");
        if slice.len() != shard_len {
            return Err(HermesError::FecError(format!(
                "data shard {d_idx} len {} != shard_len {shard_len}",
                slice.len()
            )));
        }
        matrix[row * k + d_idx] = 1;
        row_ptrs.push(slice);
    }

    for (offset, &(p_idx, p_slice)) in chosen_parities.iter().enumerate() {
        if k + p_idx >= MAX_RS_SHARDS {
            return Err(HermesError::FecError(format!(
                "parity index {p_idx} out of GF(2^8) bounds for k={k}"
            )));
        }
        if p_slice.len() != shard_len {
            return Err(HermesError::FecError(format!(
                "parity shard {p_idx} len {} != shard_len {shard_len}",
                p_slice.len()
            )));
        }
        let row = present_data.len() + offset;
        for col in 0..k {
            matrix[row * k + col] = cauchy_coeff(k, p_idx, col, t);
        }
        row_ptrs.push(p_slice);
    }

    let inv = invert_gf_matrix(&matrix, k, t)?;

    // Reconstruct only the missing data shards using the inverted matrix rows.
    let mut recovered = Vec::with_capacity(missing_indices.len());
    for &missing_d in &missing_indices {
        let mut out = vec![0u8; shard_len];
        let inv_row = &inv[missing_d * k..(missing_d + 1) * k];
        for (r, &coeff) in inv_row.iter().enumerate() {
            gf_mul_add_slice(&mut out, row_ptrs[r], coeff, t);
        }
        recovered.push((missing_d, out));
    }

    let recovered_count = recovered.len();
    for (idx, shard) in recovered {
        data_shards[idx] = Some(shard);
    }
    Ok(recovered_count)
}

/// Inverts a `k × k` matrix over GF(2⁸) via Gauss-Jordan elimination.
fn invert_gf_matrix(matrix: &[u8], k: usize, t: &GfTables) -> HermesResult<Vec<u8>> {
    let mut a = matrix.to_vec();
    let mut inv = vec![0u8; k * k];
    for i in 0..k {
        inv[i * k + i] = 1;
    }

    for col in 0..k {
        let pivot_row = (col..k).find(|&r| a[r * k + col] != 0).ok_or_else(|| {
            HermesError::FecError("singular decoding matrix during RS recovery".to_string())
        })?;

        if pivot_row != col {
            for j in 0..k {
                a.swap(col * k + j, pivot_row * k + j);
                inv.swap(col * k + j, pivot_row * k + j);
            }
        }

        let pivot_val = a[col * k + col];
        if pivot_val != 1 {
            let scale = gf_inv(pivot_val, t);
            for j in 0..k {
                a[col * k + j] = gf_mul(a[col * k + j], scale, t);
                inv[col * k + j] = gf_mul(inv[col * k + j], scale, t);
            }
        }

        for r in 0..k {
            if r == col {
                continue;
            }
            let factor = a[r * k + col];
            if factor == 0 {
                continue;
            }
            for j in 0..k {
                a[r * k + j] ^= gf_mul(a[col * k + j], factor, t);
                inv[r * k + j] ^= gf_mul(inv[col * k + j], factor, t);
            }
        }
    }

    Ok(inv)
}

/// Splits a serialized payload into encrypted-body-ready FEC parity chunks protecting the leading
/// `protected_data_shards` fragments according to [`FecConfig`].
///
/// Returns an empty `Vec` when FEC does not apply to this message.
pub fn generate_prefix_fec_shards(
    msg_id: u32,
    payload: &[u8],
    max_fragment_payload: usize,
    fec: FecConfig,
) -> HermesResult<Vec<Bytes>> {
    let chunk_size = max_fragment_payload
        .saturating_sub(crate::fragment::FRAGMENT_HEADER_LEN)
        .max(64);
    let total_len = u32::try_from(payload.len()).map_err(|_| {
        HermesError::MalformedPacket("payload exceeds u32::MAX bytes for FEC".to_string())
    })?;
    let frag_count = payload.len().div_ceil(chunk_size).max(1);
    let frag_total = u16::try_from(frag_count).map_err(|_| {
        HermesError::MalformedPacket(format!("fragment count {frag_count} exceeds u16::MAX"))
    })?;

    let Some((k, m)) = fec.shard_plan(frag_total) else {
        return Ok(Vec::new());
    };

    let data_slices: Vec<&[u8]> = payload.chunks(chunk_size).take(k as usize).collect();
    let parities = rs_encode_parity(&data_slices, m as usize, chunk_size)?;

    let mut out = Vec::with_capacity(m as usize);
    for (p_idx, shard) in parities.into_iter().enumerate() {
        let header = FecParityHeader {
            msg_id,
            parity_idx: p_idx as u16,
            parity_shards: m,
            protected_data_shards: k,
            frag_total,
            total_payload_len: total_len,
        };
        out.push(header.encode_shard(&shard));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cauchy_rs_recovers_multiple_erased_leading_shards() {
        let shard_len = 256;
        let k = 8;
        let m = 4;
        let originals: Vec<Vec<u8>> = (0..k)
            .map(|i| {
                (0..shard_len)
                    .map(|j| ((i * 37 + j * 13 + 7) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = originals.iter().map(Vec::as_slice).collect();
        let parities = rs_encode_parity(&refs, m, shard_len).expect("encode");
        assert_eq!(parities.len(), m);

        // Drop shards 0, 1, 4, 7 (exactly m=4 erasures, including leading fragment 0!)
        let mut recv: Vec<Option<Vec<u8>>> = originals.iter().cloned().map(Some).collect();
        recv[0] = None;
        recv[1] = None;
        recv[4] = None;
        recv[7] = None;

        let parity_refs: Vec<(usize, &[u8])> = parities
            .iter()
            .enumerate()
            .map(|(idx, b)| (idx, b.as_ref()))
            .collect();

        let recovered = rs_recover_data(&mut recv, &parity_refs, shard_len).expect("recover");
        assert_eq!(recovered, 4);
        for i in 0..k {
            assert_eq!(recv[i].as_deref(), Some(originals[i].as_slice()));
        }
    }

    #[test]
    fn cauchy_rs_handles_short_final_shard_and_rejects_excess_loss() {
        let shard_len = 128;
        let d0 = vec![0xAAu8; shard_len];
        let d1 = vec![0x55u8; shard_len];
        let d2_short = vec![0x77u8; 43]; // shorter tail shard

        let parities = rs_encode_parity(&[&d0, &d1, &d2_short], 2, shard_len).expect("encode");

        // Drop d0 and d2_short -> recover both using 2 parity shards
        let mut recv = vec![None, Some(d1.clone()), None];
        let p_refs = vec![(0, parities[0].as_ref()), (1, parities[1].as_ref())];
        let recovered = rs_recover_data(&mut recv, &p_refs, shard_len).expect("recover");
        assert_eq!(recovered, 2);
        assert_eq!(recv[0].as_deref(), Some(d0.as_slice()));
        assert_eq!(&recv[2].as_deref().unwrap()[..43], d2_short.as_slice());
        assert!(recv[2].as_deref().unwrap()[43..].iter().all(|&b| b == 0));

        // Drop all 3 with only 2 parity -> must return FecError
        let mut unrecoverable = vec![None, None, None];
        assert!(matches!(
            rs_recover_data(&mut unrecoverable, &p_refs, shard_len),
            Err(HermesError::FecError(_))
        ));
    }

    #[test]
    fn fec_parity_header_roundtrip_and_shard_plan() {
        let cfg = FecConfig::new(0.5, 0.5);
        assert_eq!(cfg.shard_plan(1), None);
        assert_eq!(cfg.shard_plan(8), Some((4, 2)));

        let hdr = FecParityHeader {
            msg_id: 42,
            parity_idx: 1,
            parity_shards: 2,
            protected_data_shards: 4,
            frag_total: 8,
            total_payload_len: 8 * 100 - 20,
        };
        let encoded = hdr.encode_shard(&[0xAB; 100]);
        let (decoded, shard) = FecParityHeader::decode_shard(encoded).expect("decode");
        assert_eq!(decoded, hdr);
        assert_eq!(shard.len(), 100);
    }
}
