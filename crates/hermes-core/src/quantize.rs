//! Online tensor quantization and ISFR prefix-truncation codecs.
//!
//! Provides model-agnostic, pure-Rust representation codecs directly inside `hermes-core`:
//! - `FP32 <-> FP16` (`2×` bandwidth reduction)
//! - Symmetric per-tensor `FP32 <-> QINT8` (`~4×` bandwidth reduction)
//! - ISFR monotonic prefix truncation (`DTYPE_FP32_PREFIX` / `DTYPE_FP16_PREFIX`) with
//!   automatic zero-filled tail expansion

use bytes::{BufMut, Bytes, BytesMut};
use half::f16;

use crate::error::{HermesError, HermesResult};

/// Header size in bytes for symmetric quantized INT8 payloads (`f32` little-endian scale).
pub const QINT8_SCALE_HEADER_LEN: usize = 4;

#[inline]
fn validate_fp32_len(bytes: &[u8], label: &str) -> HermesResult<()> {
    if !bytes.len().is_multiple_of(4) {
        return Err(HermesError::MalformedPacket(format!(
            "{label} byte slice length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    Ok(())
}

#[inline]
fn prefix_keep_count(total_elems: usize, keep_ratio: f32) -> usize {
    if total_elems == 0 {
        return 0;
    }
    let ratio = keep_ratio.clamp(0.0, 1.0);
    ((total_elems as f32 * ratio).ceil() as usize).clamp(1, total_elems)
}

/// Converts contiguous little-endian `FP32` bytes into IEEE 754 `FP16` bytes (2× bandwidth reduction).
pub fn quantize_fp32_to_fp16(fp32_bytes: &[u8]) -> HermesResult<Bytes> {
    validate_fp32_len(fp32_bytes, "FP32")?;
    let count = fp32_bytes.len() / 4;
    let mut out = BytesMut::with_capacity(count * 2);
    for chunk in fp32_bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        out.put_slice(&f16::from_f32(v).to_le_bytes());
    }
    Ok(out.freeze())
}

/// Converts contiguous little-endian `FP16` bytes back into `FP32` bytes.
pub fn dequantize_fp16_to_fp32(fp16_bytes: &[u8]) -> HermesResult<Bytes> {
    if !fp16_bytes.len().is_multiple_of(2) {
        return Err(HermesError::MalformedPacket(format!(
            "FP16 byte slice length {} is not a multiple of 2",
            fp16_bytes.len()
        )));
    }
    let count = fp16_bytes.len() / 2;
    let mut out = BytesMut::with_capacity(count * 4);
    for chunk in fp16_bytes.as_chunks::<2>().0 {
        let v = f16::from_le_bytes(*chunk).to_f32();
        out.put_slice(&v.to_le_bytes());
    }
    Ok(out.freeze())
}

/// Performs symmetric per-tensor `FP32 -> QINT8` quantization (~4× bandwidth reduction).
///
/// Output layout: `scale: f32 (4 bytes LE) || q_0..q_{N-1}: i8 (N bytes)`.
pub fn quantize_fp32_to_qint8(fp32_bytes: &[u8]) -> HermesResult<Bytes> {
    validate_fp32_len(fp32_bytes, "FP32")?;

    let chunks = fp32_bytes.as_chunks::<4>().0;
    let mut max_abs = 0.0f32;
    for chunk in chunks {
        let v = f32::from_le_bytes(*chunk);
        if v.is_finite() {
            max_abs = max_abs.max(v.abs());
        }
    }

    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let inv_scale = 1.0 / scale;

    let mut out = BytesMut::with_capacity(QINT8_SCALE_HEADER_LEN + chunks.len());
    out.put_slice(&scale.to_le_bytes());
    for chunk in chunks {
        let v = f32::from_le_bytes(*chunk);
        let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
        out.put_i8(q);
    }
    Ok(out.freeze())
}

/// Dequantizes a `QINT8` payload (`4-byte LE f32 scale || N i8 values`) back into `FP32` bytes.
pub fn dequantize_qint8_to_fp32(qint8_bytes: &[u8]) -> HermesResult<Bytes> {
    if qint8_bytes.len() < QINT8_SCALE_HEADER_LEN {
        return Err(HermesError::BufferTooShort {
            expected: QINT8_SCALE_HEADER_LEN,
            actual: qint8_bytes.len(),
        });
    }
    let scale = f32::from_le_bytes(qint8_bytes[0..4].try_into().expect("4 bytes"));
    let quant_slice = &qint8_bytes[QINT8_SCALE_HEADER_LEN..];

    let mut out = BytesMut::with_capacity(quant_slice.len() * 4);
    for &b in quant_slice {
        let v = (b as i8 as f32) * scale;
        out.put_slice(&v.to_le_bytes());
    }
    Ok(out.freeze())
}

/// Truncates a contiguous little-endian `FP32` tensor to its leading `keep_ratio` (`0.0..=1.0`)
/// prefix elements for ISFR-inspired monotonic bandwidth adaptation (`DTYPE_FP32_PREFIX`).
///
/// For non-empty tensors, retains at least `1` leading element.
pub fn truncate_prefix_fp32(fp32_bytes: &[u8], keep_ratio: f32) -> HermesResult<Bytes> {
    validate_fp32_len(fp32_bytes, "FP32")?;
    let keep_elems = prefix_keep_count(fp32_bytes.len() / 4, keep_ratio);
    Ok(Bytes::copy_from_slice(&fp32_bytes[..keep_elems * 4]))
}

/// Expands a prefix-truncated `FP32` payload (`DTYPE_FP32_PREFIX`) back to `full_numel` elements
/// by zero-filling the omitted trailing dimensions.
pub fn expand_prefix_fp32(prefix_bytes: &[u8], full_numel: usize) -> HermesResult<Bytes> {
    validate_fp32_len(prefix_bytes, "FP32 prefix")?;
    let full_bytes = full_numel.checked_mul(4).ok_or_else(|| {
        HermesError::MalformedPacket("FP32 prefix expansion length overflow".to_string())
    })?;
    if prefix_bytes.len() > full_bytes {
        return Err(HermesError::MalformedPacket(format!(
            "FP32 prefix length {} exceeds target tensor byte length {full_bytes}",
            prefix_bytes.len()
        )));
    }
    let mut out = vec![0u8; full_bytes];
    out[..prefix_bytes.len()].copy_from_slice(prefix_bytes);
    Ok(Bytes::from(out))
}

/// Truncates a contiguous `FP32` tensor to its leading `keep_ratio` elements and quantizes them
/// into IEEE 754 `FP16` (`DTYPE_FP16_PREFIX`), combining ISFR prefix truncation with 2× quantization.
pub fn truncate_prefix_fp16(fp32_bytes: &[u8], keep_ratio: f32) -> HermesResult<Bytes> {
    validate_fp32_len(fp32_bytes, "FP32")?;
    let keep_elems = prefix_keep_count(fp32_bytes.len() / 4, keep_ratio);
    quantize_fp32_to_fp16(&fp32_bytes[..keep_elems * 4])
}

/// Dequantizes a prefix-truncated `FP16` payload (`DTYPE_FP16_PREFIX`) back into `full_numel`
/// `FP32` elements, zero-filling the omitted trailing dimensions.
pub fn expand_prefix_fp16_to_fp32(prefix_fp16: &[u8], full_numel: usize) -> HermesResult<Bytes> {
    if !prefix_fp16.len().is_multiple_of(2) {
        return Err(HermesError::MalformedPacket(format!(
            "FP16 prefix byte slice length {} is not a multiple of 2",
            prefix_fp16.len()
        )));
    }
    let kept_elems = prefix_fp16.len() / 2;
    if kept_elems > full_numel {
        return Err(HermesError::MalformedPacket(format!(
            "FP16 prefix element count {kept_elems} exceeds target tensor elements {full_numel}"
        )));
    }
    let full_bytes = full_numel.checked_mul(4).ok_or_else(|| {
        HermesError::MalformedPacket("FP16 prefix expansion length overflow".to_string())
    })?;
    let mut out = vec![0u8; full_bytes];
    for (i, chunk) in prefix_fp16.as_chunks::<2>().0.iter().enumerate() {
        let v = f16::from_le_bytes(*chunk).to_f32();
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(Bytes::from(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_truncation_fp32_and_fp16_zero_fill_tail() {
        let vals: Vec<f32> = (1..=64).map(|i| (i as f32) * 0.25).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let p32 = truncate_prefix_fp32(&raw, 0.5).expect("trunc fp32");
        assert_eq!(p32.len(), 32 * 4);
        let e32 = expand_prefix_fp32(&p32, 64).expect("expand fp32");
        assert_eq!(&e32[..32 * 4], &raw[..32 * 4]);
        assert!(e32[32 * 4..].iter().all(|&b| b == 0));

        let p16 = truncate_prefix_fp16(&raw, 0.25).expect("trunc fp16");
        assert_eq!(p16.len(), 16 * 2);
        let e16 = expand_prefix_fp16_to_fp32(&p16, 64).expect("expand fp16");
        assert_eq!(e16.len(), 64 * 4);
        for (idx, chunk) in e16.as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*chunk);
            if idx < 16 {
                assert!((v - vals[idx]).abs() < 1e-2);
            } else {
                assert_eq!(v, 0.0);
            }
        }
    }

    #[test]
    fn fp16_roundtrip_preserves_policy_embedding_precision() {
        let vals: Vec<f32> = (-64..64).map(|i| (i as f32) * 0.03125).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let fp16 = quantize_fp32_to_fp16(&raw).expect("quantize fp16");
        assert_eq!(fp16.len(), vals.len() * 2);

        let restored = dequantize_fp16_to_fp32(&fp16).expect("dequantize fp16");
        assert_eq!(restored.len(), raw.len());

        for (orig, chunk) in vals.iter().zip(restored.as_chunks::<4>().0) {
            let dec = f32::from_le_bytes(*chunk);
            assert!((orig - dec).abs() < 1e-3, "orig={orig}, dec={dec}");
        }
    }

    #[test]
    fn qint8_roundtrip_achieves_4x_reduction_within_quant_step() {
        let vals: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.02).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let q8 = quantize_fp32_to_qint8(&raw).expect("quantize qint8");
        assert_eq!(q8.len(), QINT8_SCALE_HEADER_LEN + vals.len());

        let restored = dequantize_qint8_to_fp32(&q8).expect("dequantize qint8");
        assert_eq!(restored.len(), raw.len());

        let max_err = vals
            .iter()
            .zip(restored.as_chunks::<4>().0)
            .map(|(orig, c)| (orig - f32::from_le_bytes(*c)).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.02, "max quantization error too high: {max_err}");
    }

    #[test]
    fn qint8_handles_all_zeros_without_nan() {
        let raw = vec![0u8; 32 * 4];
        let q8 = quantize_fp32_to_qint8(&raw).expect("zeros");
        let restored = dequantize_qint8_to_fp32(&q8).expect("dequant zeros");
        for chunk in restored.as_chunks::<4>().0 {
            assert_eq!(f32::from_le_bytes(*chunk), 0.0);
        }
    }
}
