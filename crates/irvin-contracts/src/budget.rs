//! Session budget tracking.
//!
//! This module defines the `BudgetTracker` trait, which is the boundary
//! between the engine, which owns the session metrics that a budget is
//! derived from, and the swarm and loop subsystems, which need to check
//! the budget and record the cost of the work they perform. The trait
//! lives in this crate rather than in the engine because the swarm crate
//! depends on the engine and the engine cannot depend on the swarm. A
//! shared trait in a leaf crate that both can depend on is the standard
//! way to break that cycle.
//!
//! Two rules are not enforced by the type system and must be honored by
//! every implementation. `check` must be idempotent, meaning that two
//! consecutive calls with no `record` in between produce the same
//! result, because callers use it as a guard before starting expensive
//! work and may consult it more than once. `record` must not fail when
//! the budget is already exhausted, because it accounts for work that
//! has already been performed and silently discarding that accounting
//! would hide real spending from the operator.

use std::fmt::Debug;

/// Tracks the token, call, and dollar budget of a session.
///
/// Implementations are shared across tasks, so the trait requires
/// `Send` and `Sync`. Implementations are also expected to be cheap to
/// call, because `check` runs before every expensive operation and
/// `record` runs after every LLM call.
pub trait BudgetTracker: Send + Sync + Debug {
    /// Returns an error describing why the budget is exhausted, or
    /// `Ok(())` when the caller may proceed. The error message is meant
    /// to be shown to the operator, so it should name the budget and the
    /// amount spent so far rather than returning a generic failure.
    ///
    /// The call must be idempotent: two consecutive invocations with no
    /// `record` in between must return the same result.
    fn check(&self) -> Result<(), String>;

    /// Records the cost of an operation that has already completed. The
    /// call must succeed even when the budget is exhausted, because the
    /// work has been done and the accounting must reflect it. Callers
    /// use this to update the cumulative spent amount after every LLM
    /// call, every tool invocation, and every other metered operation.
    fn record(&self, tokens_in: u64, tokens_out: u64, llm_calls: u64, cost_usd: f64);

    /// Returns the total budget in US dollars, or `None` when the
    /// session is not budgeted. A `None` return means that `check` will
    /// always return `Ok(())` for this tracker.
    fn budget_usd(&self) -> Option<f64>;

    /// Returns the amount spent so far in US dollars. The value is
    /// cumulative over the lifetime of the session and never decreases.
    fn spent_usd(&self) -> f64;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Minimal implementation used to exercise the trait's shape. It
    /// stores the budget as a fixed ceiling and accumulates spending in
    /// an atomic so the type satisfies `Send + Sync`.
    #[derive(Debug)]
    struct RecordingTracker {
        budget: Option<f64>,
        spent_nano_usd: AtomicU64,
        tokens_in: AtomicU64,
        tokens_out: AtomicU64,
        llm_calls: AtomicU64,
    }

    impl RecordingTracker {
        fn new(budget: Option<f64>) -> Self {
            Self {
                budget,
                spent_nano_usd: AtomicU64::new(0),
                tokens_in: AtomicU64::new(0),
                tokens_out: AtomicU64::new(0),
                llm_calls: AtomicU64::new(0),
            }
        }
    }

    impl BudgetTracker for RecordingTracker {
        fn check(&self) -> Result<(), String> {
            match self.budget {
                None => Ok(()),
                Some(ceiling) => {
                    let spent = self.spent_usd();
                    if spent >= ceiling {
                        Err(format!(
                            "session budget exhausted: spent ${:.4} of ${:.4}",
                            spent, ceiling
                        ))
                    } else {
                        Ok(())
                    }
                }
            }
        }

        fn record(&self, tokens_in: u64, tokens_out: u64, llm_calls: u64, cost_usd: f64) {
            self.tokens_in.fetch_add(tokens_in, Ordering::Relaxed);
            self.tokens_out.fetch_add(tokens_out, Ordering::Relaxed);
            self.llm_calls.fetch_add(llm_calls, Ordering::Relaxed);
            let nanos = (cost_usd.max(0.0) * 1_000_000_000.0) as u64;
            self.spent_nano_usd.fetch_add(nanos, Ordering::Relaxed);
        }

        fn budget_usd(&self) -> Option<f64> {
            self.budget
        }

        fn spent_usd(&self) -> f64 {
            self.spent_nano_usd.load(Ordering::Relaxed) as f64 / 1_000_000_000.0
        }
    }

    #[test]
    fn tracker_without_a_budget_never_fails_the_check() {
        let tracker = RecordingTracker::new(None);
        assert_eq!(tracker.budget_usd(), None);
        for _ in 0..10 {
            assert!(tracker.check().is_ok());
        }
    }

    #[test]
    fn check_is_idempotent_when_the_budget_has_not_been_exhausted() {
        let tracker = RecordingTracker::new(Some(1.0));
        let first = tracker.check();
        let second = tracker.check();
        assert!(first.is_ok());
        assert!(second.is_ok());
    }

    #[test]
    fn record_accumulates_the_cost_and_the_check_reflects_it() {
        let tracker = RecordingTracker::new(Some(0.01));
        assert!(tracker.check().is_ok());

        tracker.record(100, 50, 1, 0.005);
        assert!((tracker.spent_usd() - 0.005).abs() < 1e-9);
        assert!(tracker.check().is_ok());

        tracker.record(100, 50, 1, 0.005);
        assert!((tracker.spent_usd() - 0.010).abs() < 1e-9);
        assert!(tracker.check().is_err());
    }

    #[test]
    fn record_still_succeeds_after_the_budget_is_exhausted() {
        // The contract says record must not fail when the budget is
        // already spent, because the work it accounts for has already
        // been performed. This test pins that rule.
        let tracker = RecordingTracker::new(Some(0.001));
        tracker.record(10, 10, 1, 0.001);
        assert!(tracker.check().is_err());

        // Recording more work must not panic, must not short circuit,
        // and must not leave the spent amount unchanged.
        tracker.record(10, 10, 1, 0.001);
        assert!((tracker.spent_usd() - 0.002).abs() < 1e-9);
    }

    #[test]
    fn spent_usd_never_decreases() {
        let tracker = RecordingTracker::new(Some(10.0));
        let mut previous = tracker.spent_usd();
        for i in 0..20 {
            tracker.record(i, i, 1, 0.001);
            let current = tracker.spent_usd();
            assert!(
                current >= previous,
                "spent_usd decreased from {previous} to {current} after record {i}"
            );
            previous = current;
        }
    }

    #[test]
    fn negative_cost_is_clamped_to_zero() {
        // The mock clamps negative costs, and the trait does not
        // document a behavior for them. The test pins the choice this
        // implementation makes so a future change to the trait's
        // expectations is caught.
        let tracker = RecordingTracker::new(None);
        tracker.record(0, 0, 0, -1.0);
        assert_eq!(tracker.spent_usd(), 0.0);
    }

    /// The trait must remain object safe so callers can hold it behind
    /// a trait object in the engine, the swarm, and the loops. A
    /// future change that adds a generic method or a method that takes
    /// `self` by value would break object safety and this test would
    /// fail at compile time rather than at every call site.
    #[test]
    fn trait_is_object_safe() {
        let tracker: Box<dyn BudgetTracker> = Box::new(RecordingTracker::new(Some(1.0)));
        assert!(tracker.check().is_ok());
        assert_eq!(tracker.budget_usd(), Some(1.0));
        assert_eq!(tracker.spent_usd(), 0.0);
    }

    /// The trait requires `Send + Sync` so implementations can be
    /// shared across tasks through an `Arc`. A future change that
    /// removes one of the bounds would break the engine's FFI layer
    /// and the swarm's budget propagation.
    #[test]
    fn trait_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync + ?Sized>() {}
        assert_send_sync::<dyn BudgetTracker>();
    }

    /// A shared tracker must be usable from multiple threads without
    /// data races. The mock uses atomics so the test exercises the
    /// concurrent path that the swarm relies on.
    #[test]
    fn shared_tracker_accumulates_from_multiple_threads() {
        use std::sync::Arc;

        let tracker = Arc::new(RecordingTracker::new(Some(1.0)));
        let mut handles = Vec::new();

        for _ in 0..8 {
            let tracker = Arc::clone(&tracker);
            handles.push(std::thread::spawn(move || {
                for _ in 0..100 {
                    tracker.record(1, 1, 1, 0.0001);
                }
            }));
        }

        for handle in handles {
            handle.join().expect("worker thread panicked");
        }

        // 8 threads times 100 records times 0.0001 dollars equals 0.08
        // dollars. Floating point accumulation through the integer
        // nanosecond counter is exact enough for this magnitude.
        let spent = tracker.spent_usd();
        assert!(
            (spent - 0.08).abs() < 1e-6,
            "expected about 0.08 dollars, got {spent}"
        );
        assert!(tracker.check().is_ok());
    }
}
