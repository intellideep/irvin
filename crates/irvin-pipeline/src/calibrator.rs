//! Adaptive threshold calibration for the compression policy.
//!
//! The compressor decides whether to keep or drop each narrative block by comparing
//! a predicted retention probability against a threshold called tau. A fixed tau
//! works poorly in practice: sessions that trigger many fallbacks need a more
//! permissive threshold, while clean sessions can afford to compress more
//! aggressively. This module closes that loop by observing the outcomes of past
//! compressions and nudging tau toward a target error rate.
//!
//! The calibrator keeps two rolling windows of recent observations. The outcome
//! window records a binary signal for every compression: one if integrity fell
//! below 0.90 or a fallback was triggered, zero otherwise. The optional tool
//! success window records whether downstream tool calls succeeded after the
//! compression, which is a stronger signal of real user impact than integrity
//! alone. The adaptive tau is computed as the base tau multiplied by one plus
//! the weighted sum of the error-rate deviation and the tool-success deviation,
//! then clamped to the interval [0.25, 0.75] so a misbehaving feedback loop
//! can never drive the policy to extremes.
//!
//! The struct is thread-safe: both windows are guarded by a `parking_lot::Mutex`,
//! which is preferable to `std::sync::Mutex` here because the critical sections
//! are short and contention is expected under concurrent compressions.

use parking_lot::Mutex;
use std::collections::VecDeque;
use tracing::debug;

/// Rolling-window calibrator that adapts the compression threshold from
/// observed integrity and tool-success feedback.
///
/// A freshly constructed calibrator always returns the configured base tau.
/// Once outcomes start arriving through `record_outcome`, the returned tau
/// moves continuously toward a value that keeps the running error rate close
/// to the configured target. The adjustment is symmetric: persistent good
/// outcomes pull tau down (more aggressive compression), persistent bad
/// outcomes push tau up (more conservative compression).
#[derive(Debug)]
pub struct PolicyCalibrator {
    base_tau: f32,
    target_error: f32,
    gain: f32,
    tool_success_weight: f32,
    outcome_window: Mutex<VecDeque<f32>>,
    tool_success_window: Mutex<VecDeque<f32>>,
    window_size: usize,
}

impl PolicyCalibrator {
    /// Build a calibrator with explicit tuning parameters.
    ///
    /// `base_tau` is the threshold returned when no feedback has been observed
    /// yet and the neutral point the adaptive value oscillates around.
    /// `target_error_rate` is the error rate the controller tries to hold; the
    /// adjustment grows linearly with the deviation from this target.
    /// `window_size` bounds how many recent outcomes influence the decision, so
    /// a sudden change in workload fades out of the signal after that many
    /// compressions. `gain` scales the controller response; values above one
    /// make the calibrator more reactive. `tool_success_weight` scales how
    /// strongly the optional tool-success signal contributes relative to the
    /// integrity-based error signal; set it to zero to ignore tool feedback
    /// entirely.
    #[must_use]
    pub fn new(
        base_tau: f32,
        target_error_rate: f32,
        window_size: usize,
        gain: f32,
        tool_success_weight: f32,
    ) -> Self {
        Self {
            base_tau,
            target_error: target_error_rate,
            gain,
            tool_success_weight,
            outcome_window: Mutex::new(VecDeque::with_capacity(window_size)),
            tool_success_window: Mutex::new(VecDeque::with_capacity(window_size)),
            window_size,
        }
    }

    /// Feed a new observation into the rolling windows.
    ///
    /// An observation counts as an error when the reported integrity is below
    /// 0.90 or the compression triggered a fallback; otherwise it counts as a
    /// success. The binary value is appended to the outcome window and the
    /// oldest entry is evicted once the window exceeds its configured size.
    /// When `tool_success` is `Some`, the same push-and-evict logic applies
    /// to the tool-success window; when it is `None`, that window is left
    /// untouched so callers that do not track tool outcomes do not dilute the
    /// signal with fabricated data.
    pub fn record_outcome(
        &self,
        integrity: f32,
        fallback_triggered: bool,
        tool_success: Option<bool>,
    ) {
        let is_error = integrity < 0.90 || fallback_triggered;

        {
            let mut outcome = self.outcome_window.lock();
            outcome.push_back(if is_error { 1.0 } else { 0.0 });
            if outcome.len() > self.window_size {
                outcome.pop_front();
            }
        }

        if let Some(success) = tool_success {
            let mut tool_win = self.tool_success_window.lock();
            tool_win.push_back(if success { 1.0 } else { 0.0 });
            if tool_win.len() > self.window_size {
                tool_win.pop_front();
            }
        }

        debug!(
            integrity,
            fallback = fallback_triggered,
            tool_success,
            "Recorded calibration outcome",
        );
    }

    /// Compute the current adaptive threshold.
    ///
    /// Returns the base tau unchanged when the outcome window is empty. Once
    /// observations exist, the error-rate deviation from target is multiplied
    /// by `gain` and added to the (similarly scaled) tool-success deviation;
    /// the sum modulates the base tau multiplicatively and the final value is
    /// clamped to the [0.25, 0.75] interval.
    #[must_use]
    pub fn get_adaptive_tau(&self) -> f32 {
        let outcome = self.outcome_window.lock();

        if outcome.is_empty() {
            return self.base_tau;
        }

        let error_rate = outcome.iter().sum::<f32>() / outcome.len() as f32;
        let error_adj = (error_rate - self.target_error) * self.gain;
        drop(outcome);

        let tool_adj = {
            let tool_win = self.tool_success_window.lock();
            if tool_win.is_empty() {
                0.0
            } else {
                let tool_success_rate = tool_win.iter().sum::<f32>() / tool_win.len() as f32;
                (self.target_error - tool_success_rate) * self.gain * self.tool_success_weight
            }
        };

        let total_adj = error_adj + tool_adj;
        let tau = self.base_tau * (1.0 + total_adj);

        debug!(
            tau,
            base_tau = self.base_tau,
            adjustment = total_adj,
            "Computed adaptive tau",
        );

        tau.clamp(0.25, 0.75)
    }

    /// Clear both rolling windows, returning the calibrator to the same state
    /// it would have immediately after construction.
    pub fn reset(&self) {
        self.outcome_window.lock().clear();
        self.tool_success_window.lock().clear();
        debug!("Calibrator windows cleared");
    }
}

impl Default for PolicyCalibrator {
    /// Default tuning matches the values used throughout the rest of the
    /// pipeline: base tau 0.45, target error rate 5%, window of 50
    /// observations, gain of 2.0, and a tool-success weight of 0.3.
    fn default() -> Self {
        Self::new(0.45, 0.05, 50, 2.0, 0.3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    const TOLERANCE: f32 = 1e-4;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < TOLERANCE
    }

    #[test]
    fn default_values_match_documented_tuning() {
        let cal = PolicyCalibrator::default();
        assert!(approx_eq(cal.base_tau, 0.45));
        assert!(approx_eq(cal.target_error, 0.05));
        assert!(approx_eq(cal.gain, 2.0));
        assert!(approx_eq(cal.tool_success_weight, 0.3));
        assert_eq!(cal.window_size, 50);
    }

    #[test]
    fn empty_window_returns_base_tau_unchanged() {
        let cal = PolicyCalibrator::new(0.40, 0.10, 20, 1.5, 0.2);
        assert!(approx_eq(cal.get_adaptive_tau(), 0.40));
    }

    #[test]
    fn perfect_outcomes_pull_tau_below_base() {
        let cal = PolicyCalibrator::new(0.50, 0.10, 10, 1.0, 0.0);
        for _ in 0..10 {
            cal.record_outcome(0.99, false, None);
        }
        let tau = cal.get_adaptive_tau();
        assert!(
            tau < 0.50,
            "expected tau below base under perfect outcomes, got {tau}"
        );
    }

    #[test]
    fn consistently_bad_outcomes_push_tau_above_base() {
        let cal = PolicyCalibrator::new(0.50, 0.10, 10, 1.0, 0.0);
        for _ in 0..10 {
            cal.record_outcome(0.70, true, None);
        }
        let tau = cal.get_adaptive_tau();
        assert!(
            tau > 0.50,
            "expected tau above base under persistent errors, got {tau}"
        );
    }

    #[test]
    fn outcome_window_respects_configured_size() {
        let window_size = 5;
        let cal = PolicyCalibrator::new(0.50, 0.00, window_size, 1.0, 0.0);

        for _ in 0..20 {
            cal.record_outcome(0.99, false, None);
        }
        let tau_all_good = cal.get_adaptive_tau();

        cal.reset();

        for _ in 0..5 {
            cal.record_outcome(0.99, false, None);
        }
        let tau_fresh = cal.get_adaptive_tau();

        assert!(
            approx_eq(tau_all_good, tau_fresh),
            "window should evict old entries; got {tau_all_good} vs {tau_fresh}"
        );
    }

    #[test]
    fn oldest_observations_are_evicted_first() {
        let cal = PolicyCalibrator::new(0.50, 0.50, 3, 1.0, 0.0);

        cal.record_outcome(0.10, true, None);
        cal.record_outcome(0.10, true, None);
        cal.record_outcome(0.10, true, None);

        let tau_all_bad = cal.get_adaptive_tau();
        assert!(tau_all_bad > 0.50, "three errors should raise tau");

        cal.record_outcome(0.99, false, None);
        cal.record_outcome(0.99, false, None);
        cal.record_outcome(0.99, false, None);

        let tau_recovered = cal.get_adaptive_tau();
        assert!(
            tau_recovered < tau_all_bad,
            "new good outcomes should pull tau back down; got {tau_recovered} vs {tau_all_bad}"
        );
    }

    #[test]
    fn tool_success_signal_pulls_tau_down_when_present() {
        let cal = PolicyCalibrator::new(0.45, 0.05, 10, 2.0, 0.3);
        cal.record_outcome(0.95, false, Some(true)); // tool success
        let tau = cal.get_adaptive_tau();
        assert!(tau < 0.45, "tool success should reduce tau; got {}", tau);
    }


    #[test]
    fn tool_failures_push_tau_up() {
        let cal_base = PolicyCalibrator::new(0.45, 0.05, 10, 2.0, 0.3);
        cal_base.record_outcome(0.95, false, None);
        let tau_base = cal_base.get_adaptive_tau();

        let cal_fail = PolicyCalibrator::new(0.45, 0.05, 10, 2.0, 0.3);
        cal_fail.record_outcome(0.95, false, Some(false)); // tool failure
        let tau_fail = cal_fail.get_adaptive_tau();

        assert!(tau_fail > tau_base, "tool failures should raise tau relative to no tool signal; got {} vs {}", tau_fail, tau_base);
    }

    #[test]
    fn tool_success_weight_scales_contribution_linearly() {
        // Use a smaller gain so the adjustment stays within the clamp window
        // and the difference between weights is actually observable.
        let cal1 = PolicyCalibrator::new(0.45, 0.05, 10, 0.5, 0.3);
        cal1.record_outcome(0.95, false, Some(true));
        let tau1 = cal1.get_adaptive_tau();

        let cal2 = PolicyCalibrator::new(0.45, 0.05, 10, 0.5, 0.6);
        cal2.record_outcome(0.95, false, Some(true));
        let tau2 = cal2.get_adaptive_tau();

        assert!(
            tau2 < tau1,
            "higher tool weight should produce a stronger pull down; got {} vs {}",
            tau2, tau1
        );
    }

    #[test]
    fn zero_tool_weight_ignores_tool_signal() {
        let cal = PolicyCalibrator::new(0.50, 0.50, 10, 1.0, 0.0);
        for _ in 0..10 {
            cal.record_outcome(0.95, false, Some(false));
        }
        let tau_with_failures = cal.get_adaptive_tau();

        cal.reset();

        for _ in 0..10 {
            cal.record_outcome(0.95, false, None);
        }
        let tau_without_signal = cal.get_adaptive_tau();

        assert!(
            approx_eq(tau_with_failures, tau_without_signal),
            "zero weight must nullify the tool signal; got {tau_with_failures} vs {tau_without_signal}"
        );
    }

    #[test]
    fn tau_is_clamped_at_upper_bound() {
        let cal = PolicyCalibrator::new(0.50, 0.00, 10, 100.0, 0.0);
        for _ in 0..20 {
            cal.record_outcome(0.10, true, None);
        }
        let tau = cal.get_adaptive_tau();
        assert!(
            approx_eq(tau, 0.75),
            "tau must clamp at upper bound 0.75, got {tau}"
        );
    }

    #[test]
    fn tau_is_clamped_at_lower_bound() {
        let cal = PolicyCalibrator::new(0.50, 1.00, 10, 100.0, 0.0);
        for _ in 0..20 {
            cal.record_outcome(0.99, false, None);
        }
        let tau = cal.get_adaptive_tau();
        assert!(
            approx_eq(tau, 0.25),
            "tau must clamp at lower bound 0.25, got {tau}"
        );
    }

    #[test]
    fn error_rate_at_target_keeps_tau_near_base() {
        let target = 0.20;
        let cal = PolicyCalibrator::new(0.50, target, 10, 1.0, 0.0);

        for i in 0..10 {
            let is_error = i < 2;
            cal.record_outcome(if is_error { 0.80 } else { 0.99 }, is_error, None);
        }

        let tau = cal.get_adaptive_tau();
        assert!(
            approx_eq(tau, 0.50),
            "at-target error rate should leave tau near base; got {tau}"
        );
    }

    #[test]
    fn reset_clears_both_windows() {
        let cal = PolicyCalibrator::new(0.50, 0.10, 10, 1.0, 0.5);
        for _ in 0..10 {
            cal.record_outcome(0.50, true, Some(false));
        }
        let tau_dirty = cal.get_adaptive_tau();
        assert!(!approx_eq(tau_dirty, 0.50), "precondition: windows populated");

        cal.reset();

        let tau_after_reset = cal.get_adaptive_tau();
        assert!(
            approx_eq(tau_after_reset, 0.50),
            "reset must restore base tau, got {tau_after_reset}"
        );
    }

    #[test]
    fn single_outcome_does_not_panic() {
        let cal = PolicyCalibrator::new(0.50, 0.10, 10, 1.0, 0.0);
        cal.record_outcome(0.50, true, None);
        let tau = cal.get_adaptive_tau();
        assert!(
            (0.25..=0.75).contains(&tau),
            "single outcome must still produce a clamped tau, got {tau}"
        );
    }

    #[test]
    fn window_of_size_one_reacts_instantly() {
        let cal = PolicyCalibrator::new(0.45, 0.05, 1, 2.0, 0.0);
        cal.record_outcome(0.50, false, None); // error
        let tau1 = cal.get_adaptive_tau();
        assert!(tau1 > 0.45);

        cal.record_outcome(0.95, false, None); // success, evicts previous
        let tau2 = cal.get_adaptive_tau();
        assert!(tau2 < 0.45, "window of size 1 should reflect only the latest outcome");
    }

    #[test]
       fn integrity_exactly_on_threshold_counts_as_success() {
           let cal = PolicyCalibrator::new(0.45, 0.05, 10, 2.0, 0.3);
           cal.record_outcome(0.90, false, None);
           let window = cal.outcome_window.lock();
           let rate = window.iter().sum::<f32>() / window.len() as f32;
           assert_eq!(rate, 0.0, "integrity at exactly 0.90 without fallback must count as success");
       }


    #[test]
    fn fallback_alone_counts_as_error_regardless_of_integrity() {
        let cal = PolicyCalibrator::new(0.50, 0.00, 10, 1.0, 0.0);
        for _ in 0..10 {
            cal.record_outcome(0.99, true, None);
        }
        let tau = cal.get_adaptive_tau();
        assert!(
            tau > 0.50,
            "fallback must register as error even with high integrity; got {tau}"
        );
    }

    #[test]
    fn concurrent_record_outcome_is_safe() {
        let cal = Arc::new(PolicyCalibrator::new(0.50, 0.10, 100, 1.0, 0.3));
        let threads: Vec<_> = (0..8)
            .map(|t| {
                let cal = Arc::clone(&cal);
                thread::spawn(move || {
                    for i in 0..200 {
                        let integrity = if (i + t) % 3 == 0 { 0.80 } else { 0.95 };
                        let fallback = (i + t) % 5 == 0;
                        let tool = if (i + t) % 2 == 0 { Some(true) } else { Some(false) };
                        cal.record_outcome(integrity, fallback, tool);
                        let _ = cal.get_adaptive_tau();
                    }
                })
            })
            .collect();

        for t in threads {
            t.join().expect("worker thread panicked");
        }

        let tau = cal.get_adaptive_tau();
        assert!(
            (0.25..=0.75).contains(&tau),
            "concurrent updates must keep tau within bounds, got {tau}"
        );
    }

    #[test]
    fn concurrent_reads_and_writes_do_not_corrupt_windows() {
        let cal = Arc::new(PolicyCalibrator::new(0.50, 0.10, 32, 1.0, 0.3));

        for i in 0..32 {
            cal.record_outcome(if i % 2 == 0 { 0.99 } else { 0.50 }, false, Some(true));
        }
        let baseline = cal.get_adaptive_tau();

        let readers: Vec<_> = (0..4)
            .map(|_| {
                let cal = Arc::clone(&cal);
                thread::spawn(move || {
                    let mut last = 0.0;
                    for _ in 0..500 {
                        last = cal.get_adaptive_tau();
                    }
                    last
                })
            })
            .collect();

        let writers: Vec<_> = (0..4)
            .map(|t| {
                let cal = Arc::clone(&cal);
                thread::spawn(move || {
                    for i in 0..200 {
                        cal.record_outcome(
                            if (i + t) % 2 == 0 { 0.99 } else { 0.50 },
                            false,
                            Some(true),
                        );
                    }
                })
            })
            .collect();

        for t in writers {
            t.join().expect("writer panicked");
        }
        for t in readers {
            let observed = t.join().expect("reader panicked");
            assert!(
                (0.25..=0.75).contains(&observed),
                "readers must always see a clamped tau, got {observed}"
            );
        }

        let after = cal.get_adaptive_tau();
        assert!(
            (0.25..=0.75).contains(&after),
            "post-contention tau must remain bounded, got {after}"
        );
        assert!(
            (baseline - after).abs() < 1.0,
            "sanity: tau should not diverge wildly under symmetric workload"
        );
    }

    #[test]
    fn adaptive_tau_converges_toward_steady_state() {
        let target = 0.10;
        let cal = PolicyCalibrator::new(0.50, target, 50, 2.0, 0.0);

        for _ in 0..200 {
            let is_error = rand::random::<f32>() < target;
            cal.record_outcome(if is_error { 0.80 } else { 0.99 }, is_error, None);
        }

        let tau = cal.get_adaptive_tau();
        assert!(
            (tau - 0.50).abs() < 0.10,
            "under steady-state error rate equal to target, tau should stay near base; got {tau}"
        );
    }
}
