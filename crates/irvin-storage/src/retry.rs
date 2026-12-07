//! Exponential backoff retry logic for transient failures.
//!
//! This module provides a generic retry mechanism with jittered exponential
//! backoff for operations that may fail due to transient issues such as
//! network blips, Redis reconnections, or temporary service unavailability.

use irvin_core::{IrvinError, Result};
use std::future::Future;
use std::time::Duration;
use tokio::time::sleep;
use tracing::{debug, warn};

/// Execute an async operation with exponential backoff retry.
///
/// This function attempts to execute the provided operation up to `max_retries + 1`
/// times (one initial attempt plus `max_retries` retries). If the operation succeeds,
/// it returns the result immediately. If it fails with a retryable error, it waits
/// with exponential backoff before retrying. If it fails with a non-retryable error
/// or exhausts all retries, it returns the error.
pub async fn retry_with_backoff<F, Fut, T>(
    mut operation: F,
    operation_name: &str,
    max_retries: u32,
    base_delay: Duration,
    max_delay: Duration,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut attempt = 0u32;

    loop {
        match operation().await {
            Ok(value) => return Ok(value),
            Err(err) => {
                // Non-retryable errors fail immediately
                if !err.is_retryable() {
                    warn!(
                        "Non-retryable error in '{}': {} (category: {})",
                        operation_name,
                        err.message(),
                        err.category()
                    );
                    return Err(err);
                }

                if attempt >= max_retries {
                    warn!(
                        "All {} retries exhausted for '{}': {}",
                        max_retries,
                        operation_name,
                        err.message()
                    );
                    return Err(err);
                }

                // Calculate delay with exponential backoff + jitter
                let exp_delay = base_delay
                    .checked_mul(2u32.saturating_pow(attempt))
                    .unwrap_or(max_delay);
                let capped_delay = exp_delay.min(max_delay);

                // Add jitter: ±10% to prevent thundering herd
                let jitter_range = capped_delay.as_millis() as f64 * 0.1;
                let jitter_ms = (rand::random::<f64>() * jitter_range) as u64;
                let jitter = Duration::from_millis(jitter_ms);
                let delay = capped_delay.saturating_add(jitter).min(max_delay);

                debug!(
                    "Retry {}/{} for '{}' in {:?}: {}",
                    attempt + 1,
                    max_retries,
                    operation_name,
                    delay,
                    err.message()
                );

                sleep(delay).await;
                attempt += 1;
            }
        }
    }
}

/// Convenience wrapper for operations that should never fail.
///
/// This function wraps [`retry_with_backoff`] with sensible defaults (100ms base
/// delay, 10s max delay) and converts the final error into a critical internal
/// error if all retries are exhausted. Use this for operations where failure
/// indicates system corruption or a bug that requires immediate attention.
pub async fn retry_or_die<F, Fut, T>(
    operation: F,
    operation_name: &str,
    max_retries: u32,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    retry_with_backoff(
        operation,
        operation_name,
        max_retries,
        Duration::from_millis(100),
        Duration::from_secs(10),
    )
    .await
    .map_err(|e| {
        IrvinError::internal(format!(
            "CRITICAL: '{}' failed after {} retries: {}",
            operation_name, max_retries, e
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;
    use std::time::Instant;

    #[tokio::test]
    async fn retry_success_first_try() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    Ok::<_, IrvinError>(42)
                }
            },
            "test_op",
            3,
            Duration::from_millis(10),
            Duration::from_millis(100),
        )
        .await;

        assert_eq!(result.unwrap(), 42);
        assert_eq!(call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn retry_success_after_retries() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    let n = count.fetch_add(1, Ordering::SeqCst);
                    if n < 2 {
                        Err(IrvinError::network("transient"))
                    } else {
                        Ok(42)
                    }
                }
            },
            "test_op",
            3,
            Duration::from_millis(1),
            Duration::from_millis(10),
        )
        .await;

        assert_eq!(result.unwrap(), 42);
        assert_eq!(call_count.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn retry_exhausted() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    Err::<i32, _>(IrvinError::network("permanent failure"))
                }
            },
            "test_op",
            2,
            Duration::from_millis(1),
            Duration::from_millis(10),
        )
        .await;

        assert!(result.is_err());
        assert_eq!(call_count.load(Ordering::SeqCst), 3); // 1 initial + 2 retries
    }

    #[tokio::test]
    async fn non_retryable_error() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    // Config errors are NOT retryable
                    Err::<i32, _>(IrvinError::config("bad config"))
                }
            },
            "test_op",
            3,
            Duration::from_millis(10),
            Duration::from_millis(100),
        )
        .await;

        assert!(result.is_err());
        // Should fail immediately without retry
        assert_eq!(call_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn retry_or_die_success() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_or_die(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    let n = count.fetch_add(1, Ordering::SeqCst);
                    if n < 2 {
                        Err(IrvinError::storage("transient"))
                    } else {
                        Ok("ok")
                    }
                }
            },
            "critical_op",
            3,
        )
        .await;

        assert_eq!(result.unwrap(), "ok");
    }

    #[tokio::test]
    async fn retry_or_die_failure() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_or_die(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    Err::<&str, _>(IrvinError::storage("permanent"))
                }
            },
            "critical_op",
            2,
        )
        .await;

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("CRITICAL"));
        assert!(err.to_string().contains("critical_op"));
        assert!(err.to_string().contains("2 retries"));
        assert_eq!(call_count.load(Ordering::SeqCst), 3); // 1 initial + 2 retries
    }

    #[tokio::test]
    async fn max_retries_zero_means_no_retries() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    Err::<i32, _>(IrvinError::network("fail"))
                }
            },
            "test_op",
            0, // max_retries = 0 means no retries
            Duration::from_millis(10),
            Duration::from_millis(100),
        )
        .await;

        assert!(result.is_err());
        assert_eq!(call_count.load(Ordering::SeqCst), 1); // Only one attempt
    }

    #[tokio::test]
    async fn exponential_backoff_timing() {
        let start = Instant::now();
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let _ = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    Err::<i32, _>(IrvinError::network("fail"))
                }
            },
            "test_op",
            3,
            Duration::from_millis(10),
            Duration::from_millis(1000),
        )
        .await;

        let elapsed = start.elapsed();

        // Expected delays: ~10ms, ~20ms, ~40ms (plus jitter up to 10%)
        // Total: ~70ms minimum, but with jitter could be up to ~77ms
        assert!(
            elapsed >= Duration::from_millis(70),
            "Elapsed time {}ms should be at least 70ms",
            elapsed.as_millis()
        );
        assert!(
            elapsed < Duration::from_millis(200),
            "Elapsed time {}ms should be less than 200ms (accounting for jitter and test overhead)",
            elapsed.as_millis()
        );
        assert_eq!(call_count.load(Ordering::SeqCst), 4); // 1 initial + 3 retries
    }

    #[tokio::test]
    async fn max_delay_caps_exponential_growth() {
        let start = Instant::now();
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let _ = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    Err::<i32, _>(IrvinError::network("fail"))
                }
            },
            "test_op",
            5,
            Duration::from_millis(100),
            Duration::from_millis(150), // max_delay caps the growth
        )
        .await;

        let elapsed = start.elapsed();

        // Expected delays: 100ms, 150ms (capped), 150ms (capped), 150ms (capped), 150ms (capped)
        // Total: ~700ms minimum, but with jitter could be up to ~770ms
        assert!(
            elapsed >= Duration::from_millis(700),
            "Elapsed time {}ms should be at least 700ms",
            elapsed.as_millis()
        );
        assert!(
            elapsed < Duration::from_millis(900),
            "Elapsed time {}ms should be less than 900ms (accounting for jitter and test overhead)",
            elapsed.as_millis()
        );
        assert_eq!(call_count.load(Ordering::SeqCst), 6); // 1 initial + 5 retries
    }

    #[tokio::test]
    async fn base_delay_equals_max_delay() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    let n = count.fetch_add(1, Ordering::SeqCst);
                    if n < 2 {
                        Err(IrvinError::network("transient"))
                    } else {
                        Ok(42)
                    }
                }
            },
            "test_op",
            3,
            Duration::from_millis(50),
            Duration::from_millis(50), // base_delay = max_delay
        )
        .await;

        assert_eq!(result.unwrap(), 42);
        assert_eq!(call_count.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn jitter_is_within_bounds() {
        // This test verifies that jitter doesn't cause delays to exceed max_delay
        let start = Instant::now();
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let _ = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    Err::<i32, _>(IrvinError::network("fail"))
                }
            },
            "test_op",
            2,
            Duration::from_millis(90),
            Duration::from_millis(100), // max_delay = 100ms
        )
        .await;

        let elapsed = start.elapsed();

        // With jitter up to 10%, max delay per retry is 100ms + 10ms = 110ms
        // Expected: 90ms + jitter (up to 9ms), then 100ms + jitter (up to 10ms)
        // Total: ~190ms to ~219ms
        assert!(
            elapsed >= Duration::from_millis(190),
            "Elapsed time {}ms should be at least 190ms",
            elapsed.as_millis()
        );
        assert!(
            elapsed < Duration::from_millis(300),
            "Elapsed time {}ms should be less than 300ms (jitter should not cause excessive delays)",
            elapsed.as_millis()
        );
    }

    #[tokio::test]
    async fn storage_errors_are_retryable() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    let n = count.fetch_add(1, Ordering::SeqCst);
                    if n < 1 {
                        Err(IrvinError::storage("transient storage error"))
                    } else {
                        Ok("success")
                    }
                }
            },
            "storage_op",
            2,
            Duration::from_millis(1),
            Duration::from_millis(10),
        )
        .await;

        assert_eq!(result.unwrap(), "success");
        assert_eq!(call_count.load(Ordering::SeqCst), 2); // Storage errors are retryable
    }

    #[tokio::test]
    async fn inference_errors_are_retryable() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    let n = count.fetch_add(1, Ordering::SeqCst);
                    if n < 1 {
                        Err(IrvinError::inference("transient inference error"))
                    } else {
                        Ok(42)
                    }
                }
            },
            "inference_op",
            2,
            Duration::from_millis(1),
            Duration::from_millis(10),
        )
        .await;

        assert_eq!(result.unwrap(), 42);
        assert_eq!(call_count.load(Ordering::SeqCst), 2); // Inference errors are retryable
    }

    #[tokio::test]
    async fn validation_errors_are_not_retryable() {
        let call_count = Arc::new(AtomicU32::new(0));
        let count_clone = Arc::clone(&call_count);

        let result = retry_with_backoff(
            || {
                let count = Arc::clone(&count_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    Err::<i32, _>(IrvinError::validation("invalid input"))
                }
            },
            "validation_op",
            3,
            Duration::from_millis(10),
            Duration::from_millis(100),
        )
        .await;

        assert!(result.is_err());
        assert_eq!(call_count.load(Ordering::SeqCst), 1); // Validation errors fail immediately
    }
}
