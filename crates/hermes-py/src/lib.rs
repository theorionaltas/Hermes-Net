//! `hermes-py`: PyO3 Python bindings exposing [`PyHermesPort`] as the `hermes_net` module.

// PyO3 0.22 `#[pymethods]` macro expansions emit `PyErr::from(err)` on `PyResult` returns.
#![allow(clippy::useless_conversion)]

mod conversion;

use std::sync::Arc;
use std::time::Duration;

use hermes_core::{HermesError, HermesPort, HermesSender};
use pyo3::exceptions::{PyRuntimeError, PyTimeoutError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::conversion::{payload_to_py, py_tensor_to_latent};

fn map_hermes_err(err: HermesError) -> PyErr {
    match err {
        HermesError::Timeout => PyTimeoutError::new_err(err.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// High-performance, forward-secret semantic networking port exposed to Python MARL agents.
#[pyclass]
pub struct PyHermesPort {
    node_name: String,
    sender: HermesSender,
    receiver: Arc<tokio::sync::Mutex<HermesPort>>,
    rt: tokio::runtime::Runtime,
}

#[pymethods]
impl PyHermesPort {
    /// Creates a new `PyHermesPort`, binds its asynchronous UDP socket, and launches the
    /// background cryptographic handshake & AEAD I/O runtime.
    #[new]
    #[pyo3(signature = (node_name, task_id, listen_addr, peer_addr=None))]
    pub fn new(
        node_name: &str,
        task_id: u32,
        listen_addr: &str,
        peer_addr: Option<String>,
    ) -> PyResult<Self> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        let port = rt
            .block_on(HermesPort::bind_udp(listen_addr, task_id, peer_addr))
            .map_err(map_hermes_err)?;
        let sender = port.sender();

        Ok(Self {
            node_name: node_name.to_string(),
            sender,
            receiver: Arc::new(tokio::sync::Mutex::new(port)),
            rt,
        })
    }

    /// Logical agent name assigned at construction.
    #[getter]
    pub fn node_name(&self) -> &str {
        &self.node_name
    }

    /// Bound local UDP socket address string (e.g. `"127.0.0.1:8001"`).
    #[getter]
    pub fn local_addr(&self) -> &str {
        self.sender.local_addr()
    }

    /// Semantic task domain identifier.
    #[getter]
    pub fn task_id(&self) -> u32 {
        self.sender.task_id()
    }

    /// 32-byte Ed25519 public key serving as the globally unique Node ID.
    #[getter]
    pub fn node_id(&self) -> Vec<u8> {
        self.sender.node_id().to_vec()
    }

    /// Dynamically connects or switches this port to `peer_addr`, initiating a forward-secret handshake.
    pub fn connect(&self, py: Python<'_>, peer_addr: &str) -> PyResult<()> {
        let sender = self.sender.clone();
        let peer = peer_addr.to_string();
        py.allow_threads(|| self.rt.block_on(sender.connect(peer)))
            .map_err(map_hermes_err)
    }

    /// Returns `True` once the authenticated X25519 + Ed25519 session is established.
    pub fn is_ready(&self) -> bool {
        self.sender.is_ready()
    }

    /// Blocks (releasing the GIL) until the cryptographic handshake completes or `timeout_ms` elapses.
    #[pyo3(signature = (timeout_ms=5000))]
    pub fn wait_ready(&self, py: Python<'_>, timeout_ms: u64) -> PyResult<()> {
        let sender = self.sender.clone();
        py.allow_threads(|| {
            self.rt
                .block_on(sender.wait_ready(Duration::from_millis(timeout_ms)))
        })
        .map_err(map_hermes_err)
    }

    /// Sends a C-contiguous `float32` NumPy array (or PyTorch Tensor) over the AEAD-encrypted link.
    pub fn send_tensor(&self, py: Python<'_>, tensor: &Bound<'_, PyAny>) -> PyResult<()> {
        let (dims, dtype, raw_bytes) = py_tensor_to_latent(tensor)?;
        let sender = self.sender.clone();
        py.allow_threads(|| {
            self.rt
                .block_on(sender.send_latent(dims, dtype, raw_bytes))
        })
        .map_err(map_hermes_err)
    }

    /// Sends a discrete semantic token sequence (`list[int]`) over the AEAD-encrypted link.
    pub fn send_tokens(&self, py: Python<'_>, tokens: Vec<u32>) -> PyResult<()> {
        let sender = self.sender.clone();
        py.allow_threads(|| self.rt.block_on(sender.send_tokens(tokens)))
            .map_err(map_hermes_err)
    }

    /// Waits for the next authenticated & decrypted semantic packet (releasing the GIL while waiting)
    /// and returns a NumPy `ndarray` (for tensors), `list[int]` (for tokens), or `bytes`.
    #[pyo3(signature = (timeout_ms=None))]
    pub fn recv_tensor<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let receiver = Arc::clone(&self.receiver);
        let packet = py
            .allow_threads(|| {
                self.rt.block_on(async move {
                    let mut guard = receiver.lock().await;
                    match timeout_ms {
                        Some(ms) => guard.recv_timeout(Duration::from_millis(ms)).await,
                        None => guard.recv().await.ok_or(HermesError::ChannelClosed),
                    }
                })
            })
            .map_err(map_hermes_err)?;

        payload_to_py(py, packet.payload)
    }

    /// Returns a dictionary of packet throughput and security drop counters.
    pub fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snap = self.sender.stats();
        let dict = PyDict::new_bound(py);
        dict.set_item("packets_sent", snap.packets_sent)?;
        dict.set_item("packets_received", snap.packets_received)?;
        dict.set_item("packets_dropped_crypto", snap.packets_dropped_crypto)?;
        dict.set_item("packets_dropped_replay", snap.packets_dropped_replay)?;
        dict.set_item("packets_dropped_malformed", snap.packets_dropped_malformed)?;
        dict.set_item("handshakes_completed", snap.handshakes_completed)?;
        Ok(dict)
    }
}

#[pymodule]
fn hermes_net(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHermesPort>()?;
    Ok(())
}
