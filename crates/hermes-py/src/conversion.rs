//! Zero-copy NumPy & PyTorch contiguous memory slice conversions + online FP16/QINT8
//! quantization support for `hermes-py`.

use bytes::Bytes;
use hermes_core::{
    dequantize_fp16_to_fp32, dequantize_qint8_to_fp32, expand_prefix_fp16_to_fp32,
    expand_prefix_fp32, quantize_fp32_to_fp16, quantize_fp32_to_qint8, truncate_prefix_fp16,
    truncate_prefix_fp32, SemanticPayload, DTYPE_FP16, DTYPE_FP16_PREFIX, DTYPE_FP32,
    DTYPE_FP32_PREFIX, DTYPE_INT8, DTYPE_QINT8_SYM,
};
use numpy::ndarray::IxDyn;
use numpy::{PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Packs a dynamic NumPy shape (`1..=4` dimensions) into Hermes-Net's fixed `[u16; 4]` header.
///
/// Unused trailing axes are padded with `0` so the original rank is restored losslessly on decode.
pub fn pack_shape(shape: &[usize]) -> PyResult<[u16; 4]> {
    if shape.is_empty() || shape.len() > 4 {
        return Err(PyValueError::new_err(format!(
            "Hermes-Net LatentTensor supports 1..=4 dimensions, got {}D shape {:?}",
            shape.len(),
            shape
        )));
    }
    let mut dims = [0u16; 4];
    for (i, &dim) in shape.iter().enumerate() {
        dims[i] = u16::try_from(dim).map_err(|_| {
            PyValueError::new_err(format!(
                "tensor dimension {dim} at axis {i} exceeds u16::MAX (65535)"
            ))
        })?;
    }
    Ok(dims)
}

/// Restores a dynamic `Vec<usize>` shape from a packed `[u16; 4]` dimension array.
pub fn unpack_shape(dims: [u16; 4]) -> Vec<usize> {
    let rank = dims
        .iter()
        .rposition(|&d| d != 0)
        .map(|idx| idx + 1)
        .unwrap_or(1);
    dims[..rank].iter().map(|&d| d as usize).collect()
}

/// Extracts a flat `Vec<f32>` from a C-contiguous NumPy `ndarray` or PyTorch `Tensor`
/// (used by `PySemanticGate` for cosine-drift evaluation).
pub fn py_tensor_to_f32_vec(tensor: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(array) = tensor.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let slice = array.as_slice().map_err(|_| {
            PyValueError::new_err(
                "tensor memory is not C-contiguous; call np.ascontiguousarray(tensor) first",
            )
        })?;
        return Ok(slice.to_vec());
    }

    if tensor.hasattr("detach")? && tensor.hasattr("cpu")? && tensor.hasattr("numpy")? {
        let np_obj = tensor
            .call_method0("detach")?
            .call_method0("cpu")?
            .call_method0("numpy")?;
        if let Ok(array) = np_obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            let slice = array.as_slice().map_err(|_| {
                PyValueError::new_err(
                    "tensor memory is not C-contiguous; call tensor.contiguous() first",
                )
            })?;
            return Ok(slice.to_vec());
        }
    }

    Err(PyTypeError::new_err(
        "expected a C-contiguous float32 numpy.ndarray (or torch.Tensor)",
    ))
}

/// Extracts a contiguous `FP32` memory slice from either a NumPy `ndarray` or a duck-typed
/// PyTorch `Tensor` (via `.detach().cpu().numpy()`), optionally applying online `fp16` /
/// symmetric `int8` quantization and ISFR prefix truncation (`prefix_ratio < 1.0`).
pub fn py_tensor_to_latent(
    tensor: &Bound<'_, PyAny>,
    quantize: Option<&str>,
    prefix_ratio: Option<f32>,
) -> PyResult<([u16; 4], u8, Bytes)> {
    // Fast path: direct NumPy float32 ndarray view
    if let Ok(array) = tensor.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        return readonly_f32_array_to_latent(array, quantize, prefix_ratio);
    }

    // PyTorch Tensor compatibility path: detach().cpu().numpy() without requiring torch dependency
    if tensor.hasattr("detach")? && tensor.hasattr("cpu")? && tensor.hasattr("numpy")? {
        let np_obj = tensor
            .call_method0("detach")?
            .call_method0("cpu")?
            .call_method0("numpy")?;
        if let Ok(array) = np_obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return readonly_f32_array_to_latent(array, quantize, prefix_ratio);
        }
    }

    Err(PyTypeError::new_err(
        "expected a C-contiguous float32 numpy.ndarray (or torch.Tensor)",
    ))
}

fn readonly_f32_array_to_latent(
    array: PyReadonlyArrayDyn<'_, f32>,
    quantize: Option<&str>,
    prefix_ratio: Option<f32>,
) -> PyResult<([u16; 4], u8, Bytes)> {
    let dims = pack_shape(array.shape())?;
    let slice = array.as_slice().map_err(|_| {
        PyValueError::new_err(
            "tensor memory is not C-contiguous; call np.ascontiguousarray(tensor) first",
        )
    })?;

    // SAFETY: `slice` is a valid, immutable C-contiguous `[f32]` buffer backed by Python memory.
    let raw_slice = unsafe {
        std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
    };

    let trunc = prefix_ratio.filter(|&r| r < 1.0);

    match (quantize, trunc) {
        (None | Some("fp32"), None) => Ok((dims, DTYPE_FP32, Bytes::copy_from_slice(raw_slice))),
        (None | Some("fp32"), Some(ratio)) => {
            let bytes = truncate_prefix_fp32(raw_slice, ratio)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_FP32_PREFIX, bytes))
        }
        (Some("fp16"), None) => {
            let bytes = quantize_fp32_to_fp16(raw_slice)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_FP16, bytes))
        }
        (Some("fp16"), Some(ratio)) => {
            let bytes = truncate_prefix_fp16(raw_slice, ratio)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_FP16_PREFIX, bytes))
        }
        (Some("int8") | Some("qint8"), None) => {
            let bytes = quantize_fp32_to_qint8(raw_slice)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_QINT8_SYM, bytes))
        }
        (Some("int8") | Some("qint8"), Some(ratio)) => {
            // Zero-fill trailing elements before QINT8 so scale focuses strictly on leading prefix
            // and trailing zeros compress heavily under LZ4.
            let total_elems = slice.len();
            if total_elems == 0 {
                let bytes = quantize_fp32_to_qint8(&[])
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                return Ok((dims, DTYPE_QINT8_SYM, bytes));
            }
            let keep_elems = ((total_elems as f32 * ratio.clamp(0.0, 1.0)).ceil() as usize)
                .clamp(1, total_elems);
            let mut masked = vec![0u8; raw_slice.len()];
            let keep_bytes = (keep_elems * 4).min(raw_slice.len());
            masked[..keep_bytes].copy_from_slice(&raw_slice[..keep_bytes]);
            let bytes = quantize_fp32_to_qint8(&masked)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_QINT8_SYM, bytes))
        }
        (Some(other), _) => Err(PyValueError::new_err(format!(
            "unsupported quantize mode '{other}'; expected None, 'fp32', 'fp16', or 'int8'"
        ))),
    }
}

/// Converts a decoded [`SemanticPayload`] into a Python object:
/// - `LatentTensor(FP32)`  -> `numpy.ndarray[float32]` (direct buffer copy)
/// - `LatentTensor(FP16)`  -> auto-dequantized `numpy.ndarray[float32]`
/// - `LatentTensor(QINT8)` -> auto-dequantized `numpy.ndarray[float32]`
/// - `LatentTensor(INT8)`  -> `numpy.ndarray[int8]`
/// - `DiscreteTokens`      -> `list[int]`
/// - `RawBytes`            -> `bytes`
pub fn payload_to_py<'py>(py: Python<'py>, payload: SemanticPayload) -> PyResult<Bound<'py, PyAny>> {
    match payload {
        SemanticPayload::LatentTensor {
            dims,
            dtype,
            raw_bytes,
        } => {
            let shape = unpack_shape(dims);
            let numel: usize = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| PyValueError::new_err("tensor shape element count overflow"))?;

            match dtype {
                DTYPE_FP32 => fp32_bytes_to_numpy(py, &shape, numel, &raw_bytes),
                DTYPE_FP32_PREFIX => {
                    let fp32 = expand_prefix_fp32(&raw_bytes, numel)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    fp32_bytes_to_numpy(py, &shape, numel, &fp32)
                }
                DTYPE_FP16 => {
                    let fp32 = dequantize_fp16_to_fp32(&raw_bytes)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    fp32_bytes_to_numpy(py, &shape, numel, &fp32)
                }
                DTYPE_FP16_PREFIX => {
                    let fp32 = expand_prefix_fp16_to_fp32(&raw_bytes, numel)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    fp32_bytes_to_numpy(py, &shape, numel, &fp32)
                }
                DTYPE_QINT8_SYM => {
                    let fp32 = dequantize_qint8_to_fp32(&raw_bytes)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    fp32_bytes_to_numpy(py, &shape, numel, &fp32)
                }
                DTYPE_INT8 => {
                    if raw_bytes.len() != numel {
                        return Err(PyValueError::new_err(format!(
                            "INT8 tensor length mismatch for shape {shape:?}: expected {numel} bytes, got {}",
                            raw_bytes.len()
                        )));
                    }
                    let arr = PyArrayDyn::<i8>::zeros_bound(py, IxDyn(&shape), false);
                    unsafe {
                        let dst = arr.as_slice_mut().map_err(|e| {
                            PyValueError::new_err(format!("failed accessing NumPy buffer: {e}"))
                        })?;
                        std::ptr::copy_nonoverlapping(
                            raw_bytes.as_ptr(),
                            dst.as_mut_ptr().cast::<u8>(),
                            raw_bytes.len(),
                        );
                    }
                    Ok(arr.into_any())
                }
                other => Err(PyValueError::new_err(format!(
                    "unsupported tensor dtype code {other} for Python conversion"
                ))),
            }
        }
        SemanticPayload::DiscreteTokens(tokens) => Ok(tokens.into_py(py).into_bound(py)),
        SemanticPayload::RawBytes(raw) => Ok(PyBytes::new_bound(py, &raw).into_any()),
    }
}

fn fp32_bytes_to_numpy<'py>(
    py: Python<'py>,
    shape: &[usize],
    numel: usize,
    raw_bytes: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    let expected_bytes = numel
        .checked_mul(4)
        .ok_or_else(|| PyValueError::new_err("FP32 tensor byte length overflow"))?;
    if raw_bytes.len() != expected_bytes {
        return Err(PyValueError::new_err(format!(
            "FP32 tensor length mismatch for shape {shape:?}: expected {expected_bytes} bytes, got {}",
            raw_bytes.len()
        )));
    }

    let arr = PyArrayDyn::<f32>::zeros_bound(py, IxDyn(shape), false);
    // SAFETY: `arr` is freshly allocated, exclusively owned, and C-contiguous (`is_fortran = false`).
    unsafe {
        let dst = arr
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("failed accessing NumPy buffer: {e}")))?;
        std::ptr::copy_nonoverlapping(
            raw_bytes.as_ptr(),
            dst.as_mut_ptr().cast::<u8>(),
            raw_bytes.len(),
        );
    }
    Ok(arr.into_any())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_pack_and_unpack_roundtrip() {
        assert_eq!(pack_shape(&[128]).unwrap(), [128, 0, 0, 0]);
        assert_eq!(unpack_shape([128, 0, 0, 0]), vec![128]);

        assert_eq!(pack_shape(&[1, 128]).unwrap(), [1, 128, 0, 0]);
        assert_eq!(unpack_shape([1, 128, 0, 0]), vec![1, 128]);

        assert_eq!(pack_shape(&[2, 3, 4, 5]).unwrap(), [2, 3, 4, 5]);
        assert_eq!(unpack_shape([2, 3, 4, 5]), vec![2, 3, 4, 5]);
    }
}
