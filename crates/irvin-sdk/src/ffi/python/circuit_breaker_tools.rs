//! Circuit breaker monitoring tools for Python FFI.
//!
//! Exposes real-time state inspection of all circuit breakers managed by the
//! Irvin engine, enabling Python clients to detect degraded subsystems and
//! react to cascading failures.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::ffi::python::exceptions::IrvinBaseError;

/// Provides read-only access to circuit breaker states.
///
/// Each circuit breaker protects a critical subsystem (Redis reads, Redis
/// writes, LLM calls, LSP servers) and transitions between closed, open,
/// and half-open states based on failure rates. This tool lets Python
/// clients inspect these states without triggering side effects.
#[gen_stub_pyclass]
#[pyclass]
pub struct CircuitBreakerTools {
    engine: Arc<irvin_engine::IrvinEngine>,
}

impl std::fmt::Debug for CircuitBreakerTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CircuitBreakerTools")
            .field("available", &self.is_available_inner())
            .finish()
    }
}

impl CircuitBreakerTools {
    /// Builds a circuit-breaker tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<irvin_engine::IrvinEngine>) -> Self {
        Self { engine }
    }

    /// Check whether the circuit breaker suite is initialized.
    fn is_available_inner(&self) -> bool {
        self.engine.circuit_breakers().is_some()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl CircuitBreakerTools {
    /// Retrieve the current state of all circuit breakers.
    ///
    /// Returns a dictionary mapping circuit names to their current state.
    /// Possible states are "closed" (healthy), "open" (failing, requests
    /// rejected), and "half_open" (probing for recovery).
    ///
    /// The four monitored circuits are:
    /// - redis_read: Protects read operations against Redis
    /// - redis_write: Protects write operations against Redis
    /// - llm: Protects calls to the configured LLM provider
    /// - lsp: Protects Language Server Protocol queries
    ///
    /// Returns:
    ///     A dictionary with keys "redis_read", "redis_write", "llm", "lsp",
    ///     each mapping to a string state value.
    ///
    /// Raises:
    ///     IrvinBaseError: If the circuit breaker suite has not been
    ///     initialized by the engine.
    fn get_states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let suite = engine.circuit_breakers().ok_or_else(|| {
                    IrvinBaseError::new_err("Circuit breaker suite not initialized")
                })?;

                let states = tokio::join!(
                    suite.redis_read.state(),
                    suite.redis_write.state(),
                    suite.llm.state(),
                    suite.lsp.state(),
                );

                Ok::<_, PyErr>((
                    states.0.to_string(),
                    states.1.to_string(),
                    states.2.to_string(),
                    states.3.to_string(),
                ))
            }));

            match result {
                Ok(fut) => {
                    let (redis_read, redis_write, llm, lsp) = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("redis_read", redis_read)?;
                        dict.set_item("redis_write", redis_write)?;
                        dict.set_item("llm", llm)?;
                        dict.set_item("lsp", lsp)?;
                        Ok(dict.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Check whether all circuit breakers are in the closed (healthy) state.
    ///
    /// This is a convenience method for quick health checks. Returns true
    /// only if the suite is initialized and every circuit is closed.
    ///
    /// Returns:
    ///     True if all circuits are healthy, false otherwise.
    fn is_healthy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let Some(suite) = engine.circuit_breakers() else {
                    return Ok(false);
                };

                let states = tokio::join!(
                    suite.redis_read.state(),
                    suite.redis_write.state(),
                    suite.llm.state(),
                    suite.lsp.state(),
                );

                let all_closed = matches!(
                    states,
                    (
                        irvin_core::circuit_breaker::CircuitBreakerState::Closed,
                        irvin_core::circuit_breaker::CircuitBreakerState::Closed,
                        irvin_core::circuit_breaker::CircuitBreakerState::Closed,
                        irvin_core::circuit_breaker::CircuitBreakerState::Closed,
                    )
                );

                Ok::<_, PyErr>(all_closed)
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Check whether the circuit breaker suite has been initialized.
    ///
    /// Returns:
    ///     True if circuit breakers are available for inspection.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    fn __repr__(&self) -> String {
        let status = if self.is_available_inner() {
            "available"
        } else {
            "unavailable"
        };
        format!("CircuitBreakerTools({})", status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<irvin_engine::IrvinEngine> {
        let config = irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_circuit_breaker_tools_not_available_before_init() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());

        let tools = CircuitBreakerTools::from_engine(engine);
        assert!(!tools.is_available_inner());
    }

    #[test]
    fn test_circuit_breaker_tools_repr_unavailable() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());

        let tools = CircuitBreakerTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("unavailable"));
    }

    #[test]
    fn test_circuit_breaker_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());

        let tools = CircuitBreakerTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("CircuitBreakerTools"));
        assert!(debug_str.contains("available"));
    }

    #[test]
    fn test_from_engine_creates_tools() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());

        let tools = CircuitBreakerTools::from_engine(engine);
        assert!(!tools.is_available_inner());
    }

    #[test]
    fn test_circuit_breaker_state_enum_values() {
        use irvin_core::circuit_breaker::CircuitBreakerState;

        let closed = CircuitBreakerState::Closed;
        let open = CircuitBreakerState::Open;
        let half_open = CircuitBreakerState::HalfOpen;

        assert_eq!(closed.to_string(), "closed");
        assert_eq!(open.to_string(), "open");
        assert_eq!(half_open.to_string(), "half_open");
    }

    #[test]
    fn test_circuit_breaker_state_as_str() {
        use irvin_core::circuit_breaker::CircuitBreakerState;

        assert_eq!(CircuitBreakerState::Closed.as_str(), "closed");
        assert_eq!(CircuitBreakerState::Open.as_str(), "open");
        assert_eq!(CircuitBreakerState::HalfOpen.as_str(), "half_open");
    }

    #[test]
    fn test_circuit_breaker_state_default() {
        use irvin_core::circuit_breaker::CircuitBreakerState;

        let default_state = CircuitBreakerState::default();
        assert_eq!(default_state, CircuitBreakerState::Closed);
    }
}
