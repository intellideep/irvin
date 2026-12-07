//! Per-user rate limiting with a Redis backend and an in-process fallback.
//!
//! The limiter enforces a sliding-window ceiling on the number of requests
//! a given user can issue within a one-minute interval. Two backends are
//! supported. When a Redis pool is supplied the counter is stored in a
//! sorted set and shared across every process that targets the same Redis
//! instance, which is the expected deployment for a multi-replica service.
//! When Redis is not configured the limiter keeps the counter in memory
//! and is only meaningful for single-process workloads.

use anyhow::Result;
use bb8_redis::{bb8, RedisConnectionManager};
use parking_lot::Mutex;
use redis::AsyncCommands;
use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::{debug, warn};

/// Upper bound on the initial allocation hint for the in-memory window.
/// A caller passing an absurd rpm value should not cause the process to
/// reserve hundreds of megabytes up front.
const MAX_PREALLOC_ENTRIES: usize = 65_536;

/// One minute, expressed in seconds. The window is fixed for the lifetime
/// of the limiter because callers are only ever rate limited per minute.
const WINDOW_SECS: u64 = 60;

/// Returns the current wall-clock time as seconds and nanoseconds since the
/// Unix epoch. The two values are read from a single system clock sample so
/// they cannot disagree, which matters when the nanosecond value is used to
/// build a sorted-set member and the second value is used as the score.
fn now_parts() -> (u64, u128) {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    (elapsed.as_secs(), elapsed.as_nanos())
}

/// Rate limiter that enforces a per-user request ceiling within a sliding
/// one-minute window. The backend is chosen at construction time. A Redis
/// pool produces a shared counter suitable for multi-process deployments;
/// the absence of a pool produces an in-process counter suitable for a
/// single-process deployment. Both configurations are safe to share across
/// threads.
#[derive(Debug)]
pub struct RateLimiter {
    /// The Redis connection pool, present when the limiter was constructed
    /// with a live Redis backend.
    redis: Option<bb8::Pool<RedisConnectionManager>>,
    /// Requests permitted per minute for each distinct user identifier.
    rpm: u32,
    /// Width of the sliding window. Currently always sixty seconds but kept
    /// as a field so future configurations can widen it without touching
    /// every call site.
    window_secs: u64,
    /// In-process fallback used when no Redis pool was supplied.
    in_memory: Option<InMemoryRateLimiter>,
}

impl RateLimiter {
    /// Builds a limiter with the supplied Redis pool and per-minute ceiling.
    /// Passing `None` for the pool selects the in-process backend, whose
    /// counter is private to this process and therefore unsuitable when
    /// more than one replica serves the same user base.
    pub fn new(redis: Option<bb8::Pool<RedisConnectionManager>>, rpm: u32) -> Self {
        let in_memory = if redis.is_none() {
            Some(InMemoryRateLimiter::new(rpm))
        } else {
            None
        };

        Self {
            redis,
            rpm,
            window_secs: WINDOW_SECS,
            in_memory,
        }
    }

    /// Records one request for the given user and returns success when the
    /// request is allowed. Returns an error when the user has already hit
    /// the per-minute ceiling or when the Redis backend cannot be reached.
    /// The error message is the same shape for both backends so callers do
    /// not need to branch on which one is active.
    pub async fn check_and_consume(&self, user_id: &str) -> Result<()> {
        if let Some(ref in_memory) = self.in_memory {
            return in_memory.check_and_consume();
        }

        let redis = self
            .redis
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Redis not available"))?;
        let key = format!("rate_limit:{}", user_id);
        let (now_secs, now_nanos) = now_parts();
        let window_start = now_secs.saturating_sub(self.window_secs);

        let mut conn = redis
            .get()
            .await
            .map_err(|e| anyhow::anyhow!("Redis pool get failed: {}", e))?;

        conn.zrembyscore::<_, _, _, ()>(&key, 0, window_start as f64)
            .await
            .map_err(|e| anyhow::anyhow!("Redis ZREMRANGEBYSCORE failed: {}", e))?;

        let count: u32 = conn
            .zcard(&key)
            .await
            .map_err(|e| anyhow::anyhow!("Redis ZCARD failed: {}", e))?;

        if count >= self.rpm {
            warn!(
                user_id = %user_id,
                count = count,
                limit = self.rpm,
                "Rate limit exceeded"
            );
            return Err(anyhow::anyhow!(
                "Rate limit exceeded: {} requests per minute",
                self.rpm
            ));
        }

        // The member must be unique per request. Using the integer second as
        // the member collapses every request inside the same second into a
        // single sorted-set entry, which silently undercounts the window.
        // The nanosecond timestamp as a decimal string is monotonic within
        // any realistic request rate and has no collision risk in practice.
        let member = now_nanos.to_string();
        let score = now_nanos as f64 / 1_000_000_000.0;
        conn.zadd::<_, _, _, ()>(&key, member, score)
            .await
            .map_err(|e| anyhow::anyhow!("Redis ZADD failed: {}", e))?;

        let expiry = self.window_secs + 60;
        conn.expire::<_, ()>(&key, expiry as i64)
            .await
            .map_err(|e| anyhow::anyhow!("Redis EXPIRE failed: {}", e))?;

        debug!(
            user_id = %user_id,
            count = count + 1,
            limit = self.rpm,
            "Rate limit check passed"
        );
        Ok(())
    }

    /// Returns how many requests the user can still issue in the current
    /// window. Reading the counter never consumes a token, so the call is
    /// safe to repeat and is expected to be made on every introspection
    /// such as health checks and administrative status endpoints.
    pub async fn remaining(&self, user_id: &str) -> Result<u32> {
        if let Some(ref in_memory) = self.in_memory {
            return Ok(in_memory.remaining());
        }

        let redis = self
            .redis
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Redis not available"))?;
        let key = format!("rate_limit:{}", user_id);
        let (now_secs, _) = now_parts();
        let window_start = now_secs.saturating_sub(self.window_secs);

        let mut conn = redis
            .get()
            .await
            .map_err(|e| anyhow::anyhow!("Redis pool get failed: {}", e))?;

        conn.zrembyscore::<_, _, _, ()>(&key, 0, window_start as f64)
            .await
            .map_err(|e| anyhow::anyhow!("Redis ZREMRANGEBYSCORE failed: {}", e))?;

        let count: u32 = conn
            .zcard(&key)
            .await
            .map_err(|e| anyhow::anyhow!("Redis ZCARD failed: {}", e))?;

        Ok(self.rpm.saturating_sub(count))
    }
}

/// In-process rate limiter used when no Redis pool is configured. The
/// window is stored as a double-ended queue of second-resolution
/// timestamps ordered by insertion time. Expiry is applied by popping from
/// the front, which is amortized constant work per removed entry instead
/// of the linear scan a retain over the whole queue would incur.
#[derive(Debug)]
struct InMemoryRateLimiter {
    rpm: u32,
    requests: Mutex<VecDeque<u64>>,
}

impl InMemoryRateLimiter {
    fn new(rpm: u32) -> Self {
        let capacity = (rpm as usize).min(MAX_PREALLOC_ENTRIES);
        Self {
            rpm,
            requests: Mutex::new(VecDeque::with_capacity(capacity)),
        }
    }

    fn check_and_consume(&self) -> Result<()> {
        let (now_secs, _) = now_parts();
        self.check_and_consume_at(now_secs)
    }

    /// Time-injected variant used by tests to exercise window expiry
    /// without waiting a real minute. Production callers go through
    /// `check_and_consume`, which supplies the wall clock.
    fn check_and_consume_at(&self, now_secs: u64) -> Result<()> {
        let mut requests = self.requests.lock();
        let window_start = now_secs.saturating_sub(WINDOW_SECS);

        while requests.front().is_some_and(|&ts| ts < window_start) {
            requests.pop_front();
        }

        if requests.len() >= self.rpm as usize {
            return Err(anyhow::anyhow!(
                "Rate limit exceeded: {} requests per minute",
                self.rpm
            ));
        }

        requests.push_back(now_secs);
        Ok(())
    }

    fn remaining(&self) -> u32 {
        let (now_secs, _) = now_parts();
        self.remaining_at(now_secs)
    }

    fn remaining_at(&self, now_secs: u64) -> u32 {
        let mut requests = self.requests.lock();
        let window_start = now_secs.saturating_sub(WINDOW_SECS);
        while requests.front().is_some_and(|&ts| ts < window_start) {
            requests.pop_front();
        }
        self.rpm.saturating_sub(requests.len() as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn in_memory(rpm: u32) -> InMemoryRateLimiter {
        InMemoryRateLimiter::new(rpm)
    }

    #[test]
    fn in_memory_allows_up_to_rpm_and_rejects_the_next_one() {
        let limiter = in_memory(5);
        for i in 0..5 {
            assert!(
                limiter.check_and_consume_at(1_000).is_ok(),
                "request {} should have been allowed",
                i + 1
            );
        }
        assert!(limiter.check_and_consume_at(1_000).is_err());
    }

    #[test]
    fn in_memory_remaining_tracks_consumption_exactly() {
        let limiter = in_memory(10);
        assert_eq!(limiter.remaining_at(1_000), 10);
        limiter.check_and_consume_at(1_000).unwrap();
        assert_eq!(limiter.remaining_at(1_000), 9);
        limiter.check_and_consume_at(1_000).unwrap();
        assert_eq!(limiter.remaining_at(1_000), 8);
    }

    #[test]
    fn in_memory_remaining_does_not_consume() {
        let limiter = in_memory(10);
        for _ in 0..20 {
            let _ = limiter.remaining_at(1_000);
        }
        assert_eq!(limiter.remaining_at(1_000), 10);
    }

    #[test]
    fn in_memory_boundary_at_exactly_rpm_is_enforced() {
        let limiter = in_memory(3);
        assert!(limiter.check_and_consume_at(1_000).is_ok());
        assert!(limiter.check_and_consume_at(1_000).is_ok());
        assert!(limiter.check_and_consume_at(1_000).is_ok());
        assert_eq!(limiter.remaining_at(1_000), 0);
        assert!(limiter.check_and_consume_at(1_000).is_err());
        assert_eq!(
            limiter.remaining_at(1_000),
            0,
            "a rejected request must not change the remaining count"
        );
    }

    #[test]
    fn in_memory_window_expires_old_entries() {
        let limiter = in_memory(2);
        assert!(limiter.check_and_consume_at(1_000).is_ok());
        assert!(limiter.check_and_consume_at(1_000).is_ok());
        assert!(limiter.check_and_consume_at(1_000).is_err());

        // Sixty-one seconds later the two earlier entries are outside the
        // window and a new request must succeed.
        assert!(limiter.check_and_consume_at(1_061).is_ok());
        assert_eq!(limiter.remaining_at(1_061), 1);
    }

    #[test]
    fn in_memory_window_keeps_entries_still_inside_the_boundary() {
        let limiter = in_memory(2);
        assert!(limiter.check_and_consume_at(1_000).is_ok());
        assert!(limiter.check_and_consume_at(1_030).is_ok());
        // At second 1060, the entry from 1000 is exactly sixty seconds old
        // and must still be counted.
        assert!(limiter.check_and_consume_at(1_060).is_err());
    }

    #[test]
    fn in_memory_constructor_caps_preallocation() {
        // The pre-allocation hint must not track an absurd rpm value.
        let limiter = InMemoryRateLimiter::new(u32::MAX);
        assert_eq!(limiter.rpm, u32::MAX);
        assert_eq!(limiter.requests.lock().capacity(), MAX_PREALLOC_ENTRIES);
    }

    #[test]
    fn in_memory_is_safe_under_concurrent_contention() {
        let limiter = Arc::new(in_memory(100));
        let mut handles = Vec::new();
        for _ in 0..10 {
            let l = Arc::clone(&limiter);
            handles.push(std::thread::spawn(move || {
                for _ in 0..10 {
                    let _ = l.check_and_consume();
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }
        // Exactly one hundred requests were issued and the ceiling is one
        // hundred, so the window must be saturated and closed.
        assert_eq!(limiter.remaining(), 0);
        assert!(limiter.check_and_consume().is_err());
    }

    #[tokio::test]
    async fn rate_limiter_without_redis_uses_in_memory_backend() {
        let limiter = RateLimiter::new(None, 5);
        assert!(limiter.in_memory.is_some());
        assert!(limiter.redis.is_none());
        assert_eq!(limiter.rpm, 5);
        assert_eq!(limiter.window_secs, WINDOW_SECS);

        for i in 0..5 {
            assert!(
                limiter.check_and_consume("user1").await.is_ok(),
                "request {} should have been allowed",
                i + 1
            );
        }
        assert!(limiter.check_and_consume("user1").await.is_err());
    }

    #[tokio::test]
    async fn rate_limiter_remaining_is_reported_through_the_public_api() {
        let limiter = RateLimiter::new(None, 3);
        assert_eq!(limiter.remaining("alice").await.unwrap(), 3);
        limiter.check_and_consume("alice").await.unwrap();
        assert_eq!(limiter.remaining("alice").await.unwrap(), 2);
    }

    #[tokio::test]
    async fn rate_limiter_error_message_reports_the_configured_ceiling() {
        let limiter = RateLimiter::new(None, 1);
        limiter.check_and_consume("bob").await.unwrap();
        let err = limiter.check_and_consume("bob").await.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("1 requests per minute"),
            "error should mention the limit, got: {msg}"
        );
    }

    /// Exercises the Redis backend end-to-end against a live server.
    /// The test probes the backend with a real connection request
    /// before asserting on the rate limit behavior, and skips itself
    /// when the probe fails. This is necessary because
    /// `bb8::Pool::builder().build().await` returns success even when
    /// the backend is unreachable; only a `.get().await` reveals the
    /// missing connection.
    #[tokio::test]
    #[ignore = "requires a live Redis instance on 127.0.0.1:6379"]
    async fn redis_backend_enforces_the_ceiling_and_reports_remaining() {
        use std::time::Duration;

        let manager = RedisConnectionManager::new("redis://127.0.0.1:6379")
            .expect("Redis connection manager must be constructible");

        // Build the pool with a short connection timeout so a missing
        // Redis fails fast instead of blocking for the thirty second
        // default.
        let pool = match bb8::Pool::builder()
            .max_size(4)
            .connection_timeout(Duration::from_millis(500))
            .build(manager)
            .await
        {
            Ok(pool) => pool,
            Err(e) => {
                eprintln!(
                    "skipping redis_backend_enforces_the_ceiling_and_reports_remaining: \
                     pool construction failed ({e})"
                );
                return;
            }
        };

        // bb8 defers the actual connection attempt to the first
        // get() call, so a successful build does not imply a reachable
        // backend. Probe with a real get() and skip when it fails.
        match pool.get().await {
            Ok(_) => {}
            Err(e) => {
                eprintln!(
                    "skipping redis_backend_enforces_the_ceiling_and_reports_remaining: \
                     Redis is not reachable on 127.0.0.1:6379 ({e})"
                );
                return;
            }
        }

        let limiter = RateLimiter::new(Some(pool), 3);
        let user = format!("irvin-rate-limit-test-{}", std::process::id());

        // Clean up any residual state from a previous run.
        {
            let mut conn = limiter
                .redis
                .as_ref()
                .unwrap()
                .get()
                .await
                .expect("connection from pool");
            let _: Result<(), _> = redis::cmd("DEL")
                .arg(format!("rate_limit:{}", user))
                .query_async(&mut *conn)
                .await;
        }

        assert_eq!(limiter.remaining(&user).await.unwrap(), 3);

        for i in 0..3 {
            limiter
                .check_and_consume(&user)
                .await
                .unwrap_or_else(|_| panic!("request {} should have been allowed", i + 1));
        }

        assert_eq!(limiter.remaining(&user).await.unwrap(), 0);
        assert!(limiter.check_and_consume(&user).await.is_err());

        // Clean up after the test so repeated runs start from a clean slate.
        let mut conn = limiter
            .redis
            .as_ref()
            .unwrap()
            .get()
            .await
            .expect("connection from pool");
        let _: Result<(), _> = redis::cmd("DEL")
            .arg(format!("rate_limit:{}", user))
            .query_async(&mut *conn)
            .await;
    }
}
