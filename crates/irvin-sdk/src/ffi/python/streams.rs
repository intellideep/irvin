//! Async JSON stream adapter for Python FFI.
//!
//! Bridges Rust async channels (mpsc, broadcast) into Python async iterators,
//! enabling `async for event in stream:` patterns on the Python side. Every
//! item flowing through the stream is serialized to a JSON string before
//! crossing the FFI boundary, keeping the Python API uniform regardless of
//! the underlying Rust event type.

use std::pin::Pin;
use std::sync::Arc;

use futures::{Stream, StreamExt};
use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use tokio::sync::Mutex;

use crate::ffi::python::exceptions::IrvinStreamError;

/// A pinned, boxed, sendable stream of JSON values or string errors.
pub type JsonStream = Pin<Box<dyn Stream<Item = Result<serde_json::Value, String>> + Send>>;

/// Python-compatible async iterator wrapping a Rust JSON stream.
///
/// Supports the Python async iteration protocol (`__aiter__` / `__anext__`)
/// so that callers can consume events with `async for`. The stream raises
/// `StopAsyncIteration` when exhausted, matching PEP 492 semantics.
///
/// Two construction modes are provided: `from_mpsc` for single-producer
/// channels (loop events, healer events) and `from_broadcast` for
/// multi-consumer channels (swarm events) where lagged receivers are
/// handled gracefully with a warning payload instead of a hard error.
#[gen_stub_pyclass]
#[pyclass]
pub struct AsyncJsonStream {
    inner: Arc<Mutex<JsonStream>>,
    exhausted: Arc<std::sync::atomic::AtomicBool>,
}

impl std::fmt::Debug for AsyncJsonStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncJsonStream")
            .field(
                "exhausted",
                &self
                    .exhausted
                    .load(std::sync::atomic::Ordering::Relaxed),
            )
            .finish()
    }
}

impl AsyncJsonStream {
    /// Wrap an existing `JsonStream` into a Python-compatible async iterator.
    pub fn new(stream: JsonStream) -> Self {
        Self {
            inner: Arc::new(Mutex::new(stream)),
            exhausted: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    /// Build a stream from a single-producer mpsc channel.
    ///
    /// Each item received from the channel is passed through the mapper
    /// function to produce a JSON value. The stream ends naturally when the
    /// sender is dropped and all buffered items have been consumed.
    pub fn from_mpsc<T, F>(rx: tokio::sync::mpsc::Receiver<T>, mapper: F) -> Self
    where
        T: Send + 'static,
        F: Fn(T) -> Result<serde_json::Value, String> + Send + Sync + 'static,
    {
        let mapper = Arc::new(mapper);
        let stream = futures::stream::unfold(rx, move |mut rx| {
            let mapper = Arc::clone(&mapper);
            async move {
                match rx.recv().await {
                    Some(item) => Some((mapper(item), rx)),
                    None => None,
                }
            }
        });
        Self::new(Box::pin(stream))
    }

    /// Build a stream from a multi-consumer broadcast channel.
    ///
    /// Handles `RecvError::Lagged` by injecting a JSON warning object into
    /// the stream rather than terminating it, so that Python consumers can
    /// detect and react to backpressure. The stream ends only when the
    /// sender is dropped (`RecvError::Closed`).
    pub fn from_broadcast<T, F>(rx: tokio::sync::broadcast::Receiver<T>, mapper: F) -> Self
    where
        T: Send + 'static + Clone,
        F: Fn(T) -> Result<serde_json::Value, String> + Send + Sync + 'static,
    {
        let mapper = Arc::new(mapper);
        let stream = futures::stream::unfold(rx, move |mut rx| {
            let mapper = Arc::clone(&mapper);
            async move {
                match rx.recv().await {
                    Ok(item) => Some((mapper(item), rx)),
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        tracing::warn!(
                            lagged_messages = n,
                            "Broadcast receiver lagged behind"
                        );
                        let warning = serde_json::json!({
                            "type": "warning",
                            "message": format!(
                                "Lagged behind by {} messages",
                                n
                            ),
                        });
                        Some((Ok(warning), rx))
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => None,
                }
            }
        });
        Self::new(Box::pin(stream))
    }

    /// Check whether the stream has been fully consumed.
    fn is_stream_exhausted(&self) -> bool {
        self.exhausted
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl AsyncJsonStream {
    /// Return self as the async iterator, per the Python async iteration protocol.
    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// Fetch the next JSON string from the stream.
    ///
    /// Returns a JSON-encoded string on success. Raises `StopAsyncIteration`
    /// when the underlying Rust stream is exhausted, which signals Python's
    /// `async for` loop to terminate. Raises `IrvinStreamError` if the
    /// mapper or serialization fails.
    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.is_stream_exhausted() {
            return Err(pyo3::exceptions::PyStopAsyncIteration::new_err(""));
        }

        let stream = Arc::clone(&self.inner);
        let exhausted = Arc::clone(&self.exhausted);

        future_into_py(py, async move {
            let mut stream_guard = stream.lock().await;
            match stream_guard.next().await {
                Some(Ok(value)) => {
                    serde_json::to_string(&value)
                        .map(Some)
                        .map_err(|e| {
                            IrvinStreamError::new_err(format!(
                                "JSON serialization error: {}",
                                e
                            ))
                        })
                }
                Some(Err(e)) => Err(IrvinStreamError::new_err(format!(
                    "Stream error: {}",
                    e
                ))),
                None => {
                    exhausted.store(
                        true,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    Err(pyo3::exceptions::PyStopAsyncIteration::new_err(""))
                }
            }
        })
    }

    /// Check whether the stream has been fully consumed.
    ///
    /// Returns True after `__anext__` has raised `StopAsyncIteration`.
    /// Useful for Python callers that need to distinguish a stream that
    /// has not been started from one that has ended.
    fn is_exhausted(&self) -> bool {
        self.is_stream_exhausted()
    }

    fn __repr__(&self) -> String {
        if self.is_stream_exhausted() {
            "AsyncJsonStream(exhausted)".to_string()
        } else {
            "AsyncJsonStream(active)".to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_creates_active_stream() {
        let stream = futures::stream::empty();
        let async_stream =
            AsyncJsonStream::new(Box::pin(stream));
        assert!(!async_stream.is_exhausted());
    }

    #[test]
    fn test_repr_active() {
        let stream = futures::stream::empty();
        let async_stream =
            AsyncJsonStream::new(Box::pin(stream));
        let repr = async_stream.__repr__();
        assert_eq!(repr, "AsyncJsonStream(active)");
    }

    #[test]
    fn test_debug_impl() {
        let stream = futures::stream::empty();
        let async_stream =
            AsyncJsonStream::new(Box::pin(stream));
        let debug_str = format!("{:?}", async_stream);
        assert!(debug_str.contains("AsyncJsonStream"));
        assert!(debug_str.contains("exhausted"));
    }

    #[test]
    fn test_mark_exhausted() {
        let stream = futures::stream::empty();
        let async_stream =
            AsyncJsonStream::new(Box::pin(stream));
        assert!(!async_stream.is_exhausted());
        async_stream.exhausted.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(async_stream.is_exhausted());
    }

    #[test]
    fn test_repr_exhausted() {
        let stream = futures::stream::empty();
        let async_stream =
            AsyncJsonStream::new(Box::pin(stream));
        async_stream.exhausted.store(true, std::sync::atomic::Ordering::Relaxed);
        let repr = async_stream.__repr__();
        assert_eq!(repr, "AsyncJsonStream(exhausted)");
    }
}
