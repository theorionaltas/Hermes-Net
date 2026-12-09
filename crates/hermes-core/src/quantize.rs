//! Online tensor quantization codecs (`FP32 <-> FP16` and symmetric `FP32 <-> QINT8`).
//!
//! Reduces semantic latent bandwidth by 2× (`FP16`) or ~4× (`QINT8`) directly in Rust
//! without requiring external Python serialization layers.

use bytes::{BufMut, Bytes, BytesMut};
use half::f16;

use crate::error::{HermesError, HermesResult};

/// Header size in bytes for symmetric quantized INT8 payloads (`f32` little-endian scale).
pub const QINT8_SCALE_HEADER_LEN: usize = 4;

/// Converts contiguous little-endian `FP32` bytes into IEEE 754 `FP16` bytes (2× bandwidth reduction).
pub fn quantize_fp32_to_fp16(fp32_bytes: &[u8]) -> HermesResult<Bytes> {
    if !fp32_bytes.len().is_multiple_of(4) {
        return Err(HermesError::MalformedPacket(format!(
            "FP32 byte slice length {} is not a multiple of 4",
            fp32_bytes.len()
        )));
    }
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
    if !fp32_bytes.len().is_multiple_of(4) {
        return Err(HermesError::MalformedPacket(format!(
            "FP32 byte slice length {} is not a multiple of 4",
            fp32_bytes.len()
        )));
    }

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

#[cfg(test)]
mod tests {
    use super::*;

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
