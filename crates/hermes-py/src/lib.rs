//! `hermes-py`: PyO3 Python bindings exposing [`PyHermesPort`] as the `hermes_net` module.

// PyO3 0.22 `#[pymethods]` macro expansions emit `PyErr::from(err)` on `PyResult` returns.
#![allow(clippy::useless_conversion)]

mod conversion;

use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use hermes_core::{
    DeliveryPolicy, FecConfig, HermesError, HermesPort, HermesPortConfig, HermesSender,
    OutboundQueuePolicy, SemanticGate, SemanticGateConfig, SendOptions,
    DEFAULT_MAX_FRAGMENT_PAYLOAD,
};
use hermes_transport::UdpTransport;
use pyo3::exceptions::{PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::conversion::{payload_to_py, py_tensor_to_f32_vec, py_tensor_to_latent};

/// Process-wide shared Tokio runtime so creating dozens of `PyHermesPort` agents in a single
/// Python MARL process reuses one lightweight thread pool instead of spawning 2N OS threads.
static SHARED_RUNTIME: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();

fn shared_runtime() -> PyResult<&'static tokio::runtime::Runtime> {
    let init = SHARED_RUNTIME.get_or_init(|| {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(2);
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(workers)
            .thread_name("hermes-net-rt")
            .enable_all()
            .build()
            .map_err(|e| e.to_string())
    });
    match init {
        Ok(rt) => Ok(rt),
        Err(msg) => Err(PyRuntimeError::new_err(format!(
            "failed initializing shared Hermes-Net Tokio runtime: {msg}"
        ))),
    }
}

fn map_hermes_err(err: HermesError) -> PyErr {
    match err {
        HermesError::Timeout => PyTimeoutError::new_err(err.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn parse_node_id(bytes: &[u8]) -> PyResult<[u8; 32]> {
    bytes.try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "peer_node_id must be exactly 32 bytes, got {}",
            bytes.len()
        ))
    })
}

/// High-performance, multi-peer, forward-secret semantic networking port exposed to Python MARL agents.
#[pyclass]
pub struct PyHermesPort {
    node_name: String,
    compress_by_default: bool,
    sender: HermesSender,
    receiver: Arc<tokio::sync::Mutex<HermesPort>>,
}

#[pymethods]
impl PyHermesPort {
    /// Creates a new `PyHermesPort`, binds its asynchronous UDP socket, and launches the
    /// background multi-peer cryptographic handshake & AEAD I/O runtime on the shared thread pool.
    #[new]
    #[pyo3(signature = (
        node_name,
        task_id,
        listen_addr,
        peer_addr=None,
        peer_addrs=None,
        compress=false,
        partial_delivery_ratio=None,
        assembly_timeout_ms=200,
        max_fragment_payload=DEFAULT_MAX_FRAGMENT_PAYLOAD,
        freshness_queue=false,
        fec_prefix_ratio=None,
        fec_parity_ratio=0.5,
        telemetry_interval_ms=Some(250)
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        node_name: &str,
        task_id: u32,
        listen_addr: &str,
        peer_addr: Option<String>,
        peer_addrs: Option<Vec<String>>,
        compress: bool,
        partial_delivery_ratio: Option<f32>,
        assembly_timeout_ms: u64,
        max_fragment_payload: usize,
        freshness_queue: bool,
        fec_prefix_ratio: Option<f32>,
        fec_parity_ratio: f32,
        telemetry_interval_ms: Option<u64>,
    ) -> PyResult<Self> {
        let rt = shared_runtime()?;

        let mut config = HermesPortConfig::new(task_id)
            .with_compression(compress)
            .with_max_fragment_payload(max_fragment_payload)
            .with_queue_policy(if freshness_queue {
                OutboundQueuePolicy::FreshnessLatestPerTask
            } else {
                OutboundQueuePolicy::Fifo
            })
            .with_telemetry_interval(telemetry_interval_ms.map(Duration::from_millis));

        if let Some(prefix_ratio) = fec_prefix_ratio {
            config = config.with_fec(Some(FecConfig::new(prefix_ratio, fec_parity_ratio)));
        }

        if let Some(peer) = peer_addr {
            config = config.with_peer_addr(peer);
        }
        if let Some(peers) = peer_addrs {
            config = config.with_peer_addrs(peers);
        }

        let assembly_timeout = Duration::from_millis(assembly_timeout_ms);
        let policy = match partial_delivery_ratio {
            Some(ratio) => DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: ratio.clamp(0.0, 1.0),
                assembly_timeout,
            },
            None => DeliveryPolicy::CompleteOnly { assembly_timeout },
        };
        config = config.with_delivery_policy(policy);

        let port = rt
            .block_on(async {
                let transport = UdpTransport::bind(listen_addr)
                    .await
                    .map_err(HermesError::from)?;
                HermesPort::spawn(transport, config)
            })
            .map_err(map_hermes_err)?;
        let sender = port.sender();

        Ok(Self {
            node_name: node_name.to_string(),
            compress_by_default: compress,
            sender,
            receiver: Arc::new(tokio::sync::Mutex::new(port)),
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

    /// Primary semantic task domain identifier.
    #[getter]
    pub fn task_id(&self) -> u32 {
        self.sender.task_id()
    }

    /// 32-byte Ed25519 public key serving as the globally unique Node ID.
    #[getter]
    pub fn node_id(&self) -> Vec<u8> {
        self.sender.node_id().to_vec()
    }

    /// Connects or adds a peer address, initiating a forward-secret authenticated handshake.
    pub fn connect(&self, py: Python<'_>, peer_addr: &str) -> PyResult<()> {
        self.add_peer(py, peer_addr)
    }

    /// Adds a peer address to this port's multi-peer session mesh.
    pub fn add_peer(&self, py: Python<'_>, peer_addr: &str) -> PyResult<()> {
        let rt = shared_runtime()?;
        let sender = self.sender.clone();
        let peer = peer_addr.to_string();
        py.allow_threads(|| rt.block_on(sender.add_peer(peer)))
            .map_err(map_hermes_err)
    }

    /// Removes an authenticated peer session by its 32-byte `peer_node_id`.
    pub fn remove_peer(&self, py: Python<'_>, peer_node_id: Vec<u8>) -> PyResult<()> {
        let rt = shared_runtime()?;
        let node_id = parse_node_id(&peer_node_id)?;
        let sender = self.sender.clone();
        py.allow_threads(|| rt.block_on(sender.remove_peer(node_id)))
            .map_err(map_hermes_err)
    }

    /// Subscribes this port to receive packets on an additional semantic `task_id`.
    pub fn subscribe_task(&self, py: Python<'_>, task_id: u32) -> PyResult<()> {
        let rt = shared_runtime()?;
        let sender = self.sender.clone();
        py.allow_threads(|| rt.block_on(sender.subscribe_task(task_id)))
            .map_err(map_hermes_err)
    }

    /// Unsubscribes this port from `task_id`.
    pub fn unsubscribe_task(&self, py: Python<'_>, task_id: u32) -> PyResult<()> {
        let rt = shared_runtime()?;
        let sender = self.sender.clone();
        py.allow_threads(|| rt.block_on(sender.unsubscribe_task(task_id)))
            .map_err(map_hermes_err)
    }

    /// Returns a list of dicts describing currently connected authenticated peers.
    pub fn peers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = self.sender.peers();
        let list = PyList::empty_bound(py);
        for info in items {
            let d = PyDict::new_bound(py);
            d.set_item("node_id", info.node_id.to_vec())?;
            d.set_item("peer_addr", info.peer_addr)?;
            d.set_item("established_at_ms", info.established_at_ms)?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// Returns `True` once at least one authenticated X25519 + Ed25519 session is established.
    pub fn is_ready(&self) -> bool {
        self.sender.is_ready()
    }

    /// Blocks (releasing the GIL) until at least one peer handshake completes or `timeout_ms` elapses.
    #[pyo3(signature = (timeout_ms=5000))]
    pub fn wait_ready(&self, py: Python<'_>, timeout_ms: u64) -> PyResult<()> {
        self.wait_peers(py, 1, timeout_ms)
    }

    /// Blocks (releasing the GIL) until at least `min_peers` authenticated peers are ready.
    #[pyo3(signature = (min_peers, timeout_ms=5000))]
    pub fn wait_peers(&self, py: Python<'_>, min_peers: usize, timeout_ms: u64) -> PyResult<()> {
        let rt = shared_runtime()?;
        let sender = self.sender.clone();
        py.allow_threads(|| {
            rt.block_on(sender.wait_peers(min_peers, Duration::from_millis(timeout_ms)))
        })
        .map_err(map_hermes_err)
    }

    /// Sends a C-contiguous `float32` NumPy array (or PyTorch Tensor) over the AEAD-encrypted link.
    ///
    /// Supports optional targeted unicast (`peer_node_id`), task domain override (`task_id`),
    /// LZ4 compression (`compress=True`), online quantization (`quantize="fp16" | "int8"`),
    /// ISFR prefix truncation (`prefix_ratio=0.5`), Semantic ABR (`auto_adapt=True`),
    /// and critical control framing (`critical=True`).
    #[pyo3(signature = (
        tensor,
        task_id=None,
        compress=None,
        quantize=None,
        critical=false,
        peer_node_id=None,
        prefix_ratio=None,
        auto_adapt=false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn send_tensor(
        &self,
        py: Python<'_>,
        tensor: &Bound<'_, PyAny>,
        task_id: Option<u32>,
        compress: Option<bool>,
        quantize: Option<&str>,
        critical: bool,
        peer_node_id: Option<Vec<u8>>,
        prefix_ratio: Option<f32>,
        auto_adapt: bool,
    ) -> PyResult<()> {
        let rt = shared_runtime()?;
        let target_node = match peer_node_id {
            Some(bytes) => Some(parse_node_id(&bytes)?),
            None => None,
        };

        let mut effective_quantize = quantize;
        let mut effective_prefix = prefix_ratio;
        if auto_adapt && !critical {
            let advices = self.sender.link_advice();
            let chosen = match target_node {
                Some(id) => advices.into_iter().find(|a| a.peer_node_id == id),
                None => advices.into_iter().max_by(|a, b| {
                    a.metrics
                        .loss_rate
                        .total_cmp(&b.metrics.loss_rate)
                        .then_with(|| a.metrics.srtt_ms.total_cmp(&b.metrics.srtt_ms))
                }),
            };
            if let Some(advice) = chosen {
                if effective_quantize.is_none() {
                    effective_quantize = Some(advice.quantize.as_str());
                }
                if effective_prefix.is_none() && advice.prefix_ratio < 1.0 {
                    effective_prefix = Some(advice.prefix_ratio);
                }
            }
        }

        let (dims, dtype, raw_bytes) =
            py_tensor_to_latent(tensor, effective_quantize, effective_prefix)?;
        let options = SendOptions {
            task_id,
            compress: compress.unwrap_or(self.compress_by_default),
            critical,
        };
        let sender = self.sender.clone();
        py.allow_threads(|| {
            rt.block_on(async move {
                match target_node {
                    Some(node_id) => {
                        sender
                            .send_latent_to(node_id, dims, dtype, raw_bytes, options)
                            .await
                    }
                    None => {
                        sender
                            .send_latent_with_options(dims, dtype, raw_bytes, options)
                            .await
                    }
                }
            })
        })
        .map_err(map_hermes_err)
    }

    /// Sends a discrete semantic token sequence (`list[int]`) over the AEAD-encrypted link.
    #[pyo3(signature = (tokens, task_id=None, compress=None, critical=false, peer_node_id=None))]
    pub fn send_tokens(
        &self,
        py: Python<'_>,
        tokens: Vec<u32>,
        task_id: Option<u32>,
        compress: Option<bool>,
        critical: bool,
        peer_node_id: Option<Vec<u8>>,
    ) -> PyResult<()> {
        let rt = shared_runtime()?;
        let options = SendOptions {
            task_id,
            compress: compress.unwrap_or(self.compress_by_default),
            critical,
        };
        let target_node = match peer_node_id {
            Some(bytes) => Some(parse_node_id(&bytes)?),
            None => None,
        };
        let sender = self.sender.clone();
        py.allow_threads(|| {
            rt.block_on(async move {
                match target_node {
                    Some(node_id) => sender.send_tokens_to(node_id, tokens, options).await,
                    None => sender.send_tokens_with_options(tokens, options).await,
                }
            })
        })
        .map_err(map_hermes_err)
    }

    /// Waits for the next authenticated & decrypted semantic packet (releasing the GIL while waiting)
    /// and returns a NumPy `ndarray` (auto-dequantizing FP16/QINT8 to float32), `list[int]`, or `bytes`.
    #[pyo3(signature = (timeout_ms=None))]
    pub fn recv_tensor<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rt = shared_runtime()?;
        let receiver = Arc::clone(&self.receiver);
        let packet = py
            .allow_threads(|| {
                rt.block_on(async move {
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

    /// Returns a list of per-peer real-time network telemetry dicts (EWMA RTT, jitter, loss, backlog).
    pub fn link_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty_bound(py);
        for m in self.sender.link_metrics() {
            let d = PyDict::new_bound(py);
            d.set_item("peer_node_id", m.peer_node_id.to_vec())?;
            d.set_item("srtt_ms", m.srtt_ms)?;
            d.set_item("jitter_ms", m.jitter_ms)?;
            d.set_item("loss_rate", m.loss_rate)?;
            d.set_item("outbound_backlog", m.outbound_backlog)?;
            d.set_item("samples", m.samples)?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// Returns a list of actionable Semantic Adaptive Bitrate (ABR) advice dicts per peer.
    pub fn link_advice<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty_bound(py);
        for a in self.sender.link_advice() {
            let d = PyDict::new_bound(py);
            d.set_item("peer_node_id", a.peer_node_id.to_vec())?;
            d.set_item("quantize", a.quantize.as_str())?;
            d.set_item("prefix_ratio", a.prefix_ratio)?;
            d.set_item("fec_parity_ratio", a.fec_parity_ratio)?;
            d.set_item("srtt_ms", a.metrics.srtt_ms)?;
            d.set_item("jitter_ms", a.metrics.jitter_ms)?;
            d.set_item("loss_rate", a.metrics.loss_rate)?;
            d.set_item("outbound_backlog", a.metrics.outbound_backlog)?;
            d.set_item("samples", a.metrics.samples)?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// Returns a dictionary of packet throughput, active peers, and security drop counters.
    pub fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snap = self.sender.stats();
        let dict = PyDict::new_bound(py);
        dict.set_item("packets_sent", snap.packets_sent)?;
        dict.set_item("packets_received", snap.packets_received)?;
        dict.set_item("packets_dropped_crypto", snap.packets_dropped_crypto)?;
        dict.set_item("packets_dropped_replay", snap.packets_dropped_replay)?;
        dict.set_item("packets_dropped_malformed", snap.packets_dropped_malformed)?;
        dict.set_item("handshakes_completed", snap.handshakes_completed)?;
        dict.set_item("partial_packets_delivered", snap.partial_packets_delivered)?;
        dict.set_item("packets_superseded_stale", snap.packets_superseded_stale)?;
        dict.set_item("fec_fragments_recovered", snap.fec_fragments_recovered)?;
        dict.set_item("active_peers", snap.active_peers)?;
        Ok(dict)
    }
}

/// AoIS event-triggered semantic transmission gate combining cosine drift with a Lyapunov
/// virtual-queue bandwidth budgeter.
#[pyclass(name = "PySemanticGate")]
pub struct PySemanticGate {
    inner: Mutex<SemanticGate>,
}

#[pymethods]
impl PySemanticGate {
    /// Creates a new `PySemanticGate` with configurable aging, threshold, and byte budget.
    #[new]
    #[pyo3(signature = (
        budget_bytes_per_sec=64000.0,
        aging_rate=1.0,
        min_aois_threshold=0.05,
        lyapunov_v=0.5,
        max_silence_ms=2000
    ))]
    pub fn new(
        budget_bytes_per_sec: f64,
        aging_rate: f32,
        min_aois_threshold: f32,
        lyapunov_v: f64,
        max_silence_ms: u64,
    ) -> Self {
        let cfg = SemanticGateConfig::with_budget(budget_bytes_per_sec)
            .with_aging_rate(aging_rate)
            .with_min_aois_threshold(min_aois_threshold)
            .with_lyapunov_v(lyapunov_v)
            .with_max_silence(Duration::from_millis(max_silence_ms));
        Self {
            inner: Mutex::new(SemanticGate::new(cfg)),
        }
    }

    /// Evaluates whether `tensor` should be transmitted now and returns a decision dict.
    #[pyo3(signature = (tensor, cost_bytes=None))]
    pub fn evaluate<'py>(
        &self,
        py: Python<'py>,
        tensor: &Bound<'_, PyAny>,
        cost_bytes: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let vec = py_tensor_to_f32_vec(tensor)?;
        let cost = cost_bytes.unwrap_or_else(|| vec.len() * 4);
        let decision = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("SemanticGate lock poisoned"))?
            .evaluate(&vec, cost);

        let d = PyDict::new_bound(py);
        d.set_item("should_send", decision.should_send)?;
        d.set_item("aois_score", decision.aois_score)?;
        d.set_item("cosine_similarity", decision.cosine_similarity)?;
        d.set_item("virtual_queue_bytes", decision.virtual_queue_bytes)?;
        Ok(d)
    }

    /// Resets the gate's last-sent latent vector and drains its Lyapunov virtual queue.
    pub fn reset(&self) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("SemanticGate lock poisoned"))?
            .reset();
        Ok(())
    }
}

#[pymodule]
fn hermes_net(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHermesPort>()?;
    m.add_class::<PySemanticGate>()?;
    Ok(())
}
