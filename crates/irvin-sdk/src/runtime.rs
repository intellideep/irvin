//! Global Tokio runtime for native Rust consumers of the Irvin SDK.
//!
//! The Python FFI layer uses `pyo3_async_runtimes::tokio::future_into_py`
//! which manages its own runtime. This module provides a shared multi-thread
//! runtime for Rust code that calls async engine methods (`initialize`,
//! `shutdown`, `run_agent_task`, etc.) without a Python interpreter.
//!
//! The runtime is lazily initialized on first access and lives for the
//! entire process lifetime. Subsequent calls to `get_runtime()` return the
//! same instance.

use once_cell::sync::OnceCell;
use tracing::error;

use crate::error::SdkError;

static RUNTIME: OnceCell<tokio::runtime::Runtime> = OnceCell::new();

/// Return the global Tokio runtime, creating it on first call.
///
/// The runtime is configured as multi-threaded with all I/O and timer
/// drivers enabled. Worker thread count defaults to the number of
/// available CPU cores.
///
/// # Errors
///
/// Returns `SdkError::Internal` if the runtime cannot be created (e.g.,
/// insufficient system resources for thread creation).
pub fn get_runtime() -> Result<&'static tokio::runtime::Runtime, SdkError> {
    RUNTIME.get_or_try_init(|| {
        let num_cpus = num_cpus::get().max(1);
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(num_cpus)
            .thread_name("irvin-sdk-worker")
            .enable_all()
            .build()
            .map_err(|e| {
                error!(
                    error = %e,
                    num_cpus = num_cpus,
                    "Failed to create Tokio runtime for Irvin SDK"
                );
                SdkError::Internal(format!("Failed to create Tokio runtime: {}", e))
            })
    })
}

/// Return the number of worker threads in the global runtime.
///
/// Useful for diagnostics and for consumers that need to size their own
/// thread pools relative to the SDK runtime.
///
/// Returns `None` if the runtime has not been initialized yet.
pub fn runtime_worker_count() -> Option<usize> {
    RUNTIME.get().map(|rt| {
        rt.metrics().num_workers()
    })
}

/// Check whether the global runtime has been initialized.
///
/// This is a non-blocking check that does not trigger initialization.
pub fn is_runtime_initialized() -> bool {
    RUNTIME.get().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_runtime_succeeds() {
        let result = get_runtime();
        assert!(result.is_ok());
    }

    #[test]
    fn test_get_runtime_returns_same_instance() {
        let rt1 = get_runtime().unwrap();
        let rt2 = get_runtime().unwrap();
        assert!(std::ptr::eq(rt1, rt2));
    }

    #[test]
    fn test_is_runtime_initialized_before_first_call() {
        // After the first test runs, the runtime is already initialized.
        // This test verifies the function works correctly regardless.
        let _ = get_runtime();
        assert!(is_runtime_initialized());
    }

    #[test]
    fn test_runtime_worker_count() {
        let _ = get_runtime();
        let count = runtime_worker_count();
        assert!(count.is_some());
        let workers = count.unwrap();
        assert!(workers >= 1);
        assert!(workers <= num_cpus::get() + 1);
    }

    #[test]
    fn test_runtime_can_spawn_async_task() {
        let rt = get_runtime().unwrap();
        let result = rt.block_on(async { 42 });
        assert_eq!(result, 42);
    }

    #[test]
    fn test_runtime_supports_timer() {
        let rt = get_runtime().unwrap();
        let result = rt.block_on(async {
            let start = std::time::Instant::now();
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            start.elapsed()
        });
        assert!(result.as_millis() >= 10);
    }

    #[test]
    fn test_runtime_supports_io() {
        let rt = get_runtime().unwrap();
        let result = rt.block_on(async {
            tokio::fs::metadata(".").await.is_ok()
        });
        assert!(result);
    }

    #[test]
    fn test_runtime_concurrent_tasks() {
        let rt = get_runtime().unwrap();
        let result = rt.block_on(async {
            let mut handles = Vec::new();
            for i in 0..10 {
                handles.push(tokio::spawn(async move { i * 2 }));
            }
            let mut results = Vec::new();
            for handle in handles {
                results.push(handle.await.unwrap());
            }
            results.sort();
            results
        });
        assert_eq!(result, vec![0, 2, 4, 6, 8, 10, 12, 14, 16, 18]);
    }
}
