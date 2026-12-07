//! Adaptive policy calibration driven by memory feedback.
//!
//! The integrator watches the memory indexer for patterns in how the user
//! reacts to generated code. When the same file keeps getting rejected, the
//! compression policy is nudged toward a more conservative tau so that
//! future compression preserves more context in that area. The adjustment
//! is not permanent: the underlying `PolicyCalibrator` already has its own
//! adaptive mechanism, and the integrator simply feeds it the right signals
//! based on what the memory store tells us about user preferences.
//!
//! The analysis window is fixed at seven days. Only rejections within that
//! window are considered, and a file must accumulate at least three
//! rejections before it is flagged as high-rejection. This threshold
//! prevents a single bad day from distorting the policy.

use super::indexer::MemoryIndexer;
use super::types::FeedbackKind;
use anyhow::Result;
use irvin_pipeline::PolicyCalibrator;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, info};

const ANALYSIS_WINDOW_DAYS: u64 = 7;

const REJECTION_THRESHOLD: usize = 3;

/// Summary of a policy adjustment pass.
///
/// Captures the state before and after the analysis so callers can decide
/// whether the adjustment was meaningful and how much confidence to place
/// in it. The confidence score is derived from the sample size using a
/// logistic curve that saturates at 1.0.
#[derive(Debug, Clone)]
pub struct PolicyAdjustmentReport {
    /// How many rejections fell inside the analysis window.
    pub rejections_analyzed: usize,

    /// Files whose rejection count met or exceeded the threshold, mapped to
    /// their rejection count.
    pub files_with_high_rejections: HashMap<String, usize>,

    /// Adaptive tau before this pass ran.
    pub tau_before: f32,

    /// Adaptive tau after this pass ran.
    pub tau_after: f32,

    /// Whether the tau actually moved by more than a negligible amount.
    pub adjusted: bool,

    /// Confidence in the adjustment, from 0.0 (no data) to 1.0 (saturated).
    pub confidence: f32,
}

/// Bridges memory feedback into the compression policy calibrator.
///
/// The integrator holds references to both the memory indexer and the policy
/// calibrator. It reads rejection patterns from the indexer and translates
/// them into low-integrity outcomes that push the calibrator's adaptive tau
/// upward, making compression more conservative in the affected areas.
#[derive(Debug)]
pub struct PolicyIntegrator {
    indexer: Arc<MemoryIndexer>,
    calibrator: Arc<PolicyCalibrator>,
}

impl PolicyIntegrator {
    /// Create a new integrator wired to the given indexer and calibrator.
    #[must_use]
    pub fn new(indexer: Arc<MemoryIndexer>, calibrator: Arc<PolicyCalibrator>) -> Self {
        Self { indexer, calibrator }
    }

    /// Scan recent rejections and adjust the adaptive tau accordingly.
    ///
    /// The method pulls all active memories from the indexer, filters down
    /// to rejections within the seven-day window, groups them by file, and
    /// feeds simulated low-integrity outcomes into the calibrator for every
    /// file that crosses the rejection threshold. Each simulated outcome
    /// carries an integrity score of 0.5 with fallback triggered, which is
    /// enough to nudge the calibrator's adaptive tau upward without
    /// collapsing it entirely.
    pub async fn analyze_and_adjust(&self) -> Result<PolicyAdjustmentReport> {
        let memories = self.indexer.get_all_active();

        let cutoff = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
            - (ANALYSIS_WINDOW_DAYS * 86400);

        let recent_rejections: Vec<_> = memories
            .iter()
            .filter(|e| e.kind == FeedbackKind::RejectedChange && e.created_at >= cutoff)
            .collect();

        if recent_rejections.is_empty() {
            debug!("No recent rejections found for policy analysis");
            let current = self.calibrator.get_adaptive_tau();
            return Ok(PolicyAdjustmentReport {
                rejections_analyzed: 0,
                files_with_high_rejections: HashMap::new(),
                tau_before: current,
                tau_after: current,
                adjusted: false,
                confidence: 0.0,
            });
        }

        let mut rejections_by_file: HashMap<String, usize> = HashMap::new();
        for rejection in &recent_rejections {
            for fp in &rejection.scope.file_paths {
                let path_str = fp.display().to_string();
                *rejections_by_file.entry(path_str).or_insert(0) += 1;
            }
        }

        let high_rejection_files: HashMap<String, usize> = rejections_by_file
            .into_iter()
            .filter(|(_, count)| *count >= REJECTION_THRESHOLD)
            .collect();

        let tau_before = self.calibrator.get_adaptive_tau();

        if high_rejection_files.is_empty() {
            debug!("No files with high rejection rates found");
            return Ok(PolicyAdjustmentReport {
                rejections_analyzed: recent_rejections.len(),
                files_with_high_rejections: HashMap::new(),
                tau_before,
                tau_after: tau_before,
                adjusted: false,
                confidence: 0.0,
            });
        }

        for (file, count) in &high_rejection_files {
            let adjustments = (*count as f32 / REJECTION_THRESHOLD as f32).ceil() as u32;
            for _ in 0..adjustments {
                self.calibrator.record_outcome(
                    0.5,
                    true,
                    None,
                );
            }
            debug!(
                "Recorded {} low-integrity outcomes for {} ({} rejections)",
                adjustments, file, count
            );
        }

        let tau_after = self.calibrator.get_adaptive_tau();
        let adjusted = (tau_after - tau_before).abs() > 0.001;
        let confidence = compute_confidence(recent_rejections.len());

        if adjusted {
            info!(
                "Policy tau adjusted: {:.3} → {:.3} (confidence: {:.2}, based on {} rejections across {} files)",
                tau_before,
                tau_after,
                confidence,
                recent_rejections.len(),
                high_rejection_files.len()
            );
        }

        Ok(PolicyAdjustmentReport {
            rejections_analyzed: recent_rejections.len(),
            files_with_high_rejections: high_rejection_files,
            tau_before,
            tau_after,
            adjusted,
            confidence,
        })
    }

    /// Read the current adaptive tau from the calibrator.
    #[must_use]
    pub fn current_tau(&self) -> f32 {
        self.calibrator.get_adaptive_tau()
    }
}

/// Compute a confidence score from the number of rejection samples.
///
/// Uses a logistic curve of the form `samples / (samples + 10)` that starts
/// near zero for small samples and saturates at 1.0 as the sample count
/// grows. Ten samples yield a confidence of 0.5, which is the inflection
/// point of the curve.
fn compute_confidence(sample_count: usize) -> f32 {
    let samples = sample_count as f32;
    (samples / (samples + 10.0)).min(1.0)
}

impl PolicyAdjustmentReport {
    /// Render the report as a human-readable multi-line string.
    #[must_use]
    pub fn format_display(&self) -> String {
        use std::fmt::Write as _;

        let mut output = String::with_capacity(256);
        let _ = write!(
            output,
            "Analyzed {} rejections from the last {} days\n",
            self.rejections_analyzed, ANALYSIS_WINDOW_DAYS
        );

        if self.files_with_high_rejections.is_empty() {
            output.push_str("No files with high rejection rates found.\n");
        } else {
            output.push_str("Files with frequent rejections:\n");
            for (file, count) in &self.files_with_high_rejections {
                let _ = write!(output, "  - {} ({} rejections)\n", file, count);
            }
        }

        if self.adjusted {
            let _ = write!(
                output,
                "\nTau adjusted: {:.3} → {:.3} (confidence: {:.2})\n",
                self.tau_before, self.tau_after, self.confidence
            );
        } else {
            let _ = write!(
                output,
                "\nTau unchanged: {:.3}\n",
                self.tau_before
            );
        }

        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FeedbackKind, MemoryEntry, MemoryPriority, MemoryScope};
    use irvin_inference::SentenceEmbedder;
    use irvin_pipeline::PolicyCalibrator;
    use irvin_storage::SqliteBackend;
    use std::path::PathBuf;
    use tempfile::TempDir;
    use std::sync::Arc;

    const DUMMY_DIM: usize = 384;

    async fn build_indexer(temp_dir: &TempDir) -> Arc<MemoryIndexer> {
        let backend = Arc::new(
            SqliteBackend::new(temp_dir.path(), "test")
                .expect("in-memory sqlite backend"),
        );
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        Arc::new(
            MemoryIndexer::with_config(backend, embedder, 10_000)
                .await
                .expect("indexer creation"),
        )
    }

    fn build_calibrator() -> Arc<PolicyCalibrator> {
        Arc::new(PolicyCalibrator::new(0.45, 0.05, 50, 2.0, 0.3))
    }

    fn make_rejection(file_path: &str, created_at: u64) -> MemoryEntry {
        let mut scope = MemoryScope::default();
        scope.file_paths.push(PathBuf::from(file_path));
        MemoryEntry {
            id: uuid::Uuid::new_v4().to_string(),
            content: "Rejected change".to_string(),
            kind: FeedbackKind::RejectedChange,
            priority: MemoryPriority::Normal,
            scope,
            rejected_diff: None,
            explanation: None,
            embedding: Some(vec![0.1; DUMMY_DIM]),
            created_at,
            last_accessed: created_at,
            access_count: 0,
            active: true,
            tags: vec![],
            agent_id: "default".to_string(),
        }
    }

    fn now_secs() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    }

    #[test]
    fn compute_confidence_zero_samples_returns_zero() {
        assert_eq!(compute_confidence(0), 0.0);
    }

    #[test]
    fn compute_confidence_ten_samples_returns_half() {
        let c = compute_confidence(10);
        assert!(
            (c - 0.5).abs() < 0.01,
            "10 samples should yield ~0.5 confidence, got {}",
            c
        );
    }

    #[test]
    fn compute_confidence_large_sample_saturates_at_one() {
        let c = compute_confidence(10_000);
        assert!(
            c > 0.99,
            "Large sample count should saturate near 1.0, got {}",
            c
        );
        assert!(c <= 1.0, "Confidence must not exceed 1.0");
    }

    #[test]
    fn compute_confidence_is_monotonic() {
        let small = compute_confidence(5);
        let medium = compute_confidence(20);
        let large = compute_confidence(100);
        assert!(small < medium);
        assert!(medium < large);
    }

    #[test]
    fn report_display_shows_adjustment_details() {
        let mut files = HashMap::new();
        files.insert("src/auth.rs".to_string(), 5);
        files.insert("src/db.rs".to_string(), 3);

        let report = PolicyAdjustmentReport {
            rejections_analyzed: 8,
            files_with_high_rejections: files,
            tau_before: 0.45,
            tau_after: 0.55,
            adjusted: true,
            confidence: 0.75,
        };

        let display = report.format_display();
        assert!(display.contains("8 rejections"));
        assert!(display.contains("src/auth.rs"));
        assert!(display.contains("src/db.rs"));
        assert!(display.contains("0.45"));
        assert!(display.contains("0.55"));
        assert!(display.contains("confidence"));
        assert!(display.contains("Tau adjusted"));
    }

    #[test]
    fn report_display_shows_unchanged_when_no_adjustment() {
        let report = PolicyAdjustmentReport {
            rejections_analyzed: 0,
            files_with_high_rejections: HashMap::new(),
            tau_before: 0.45,
            tau_after: 0.45,
            adjusted: false,
            confidence: 0.0,
        };

        let display = report.format_display();
        assert!(display.contains("No files with high rejection rates"));
        assert!(display.contains("unchanged"));
        assert!(display.contains("0.45"));
        assert!(!display.contains("adjusted"));
    }

    #[test]
    fn report_display_lists_all_high_rejection_files() {
        let mut files = HashMap::new();
        files.insert("src/a.rs".to_string(), 4);
        files.insert("src/b.rs".to_string(), 5);
        files.insert("src/c.rs".to_string(), 10);

        let report = PolicyAdjustmentReport {
            rejections_analyzed: 17,
            files_with_high_rejections: files,
            tau_before: 0.45,
            tau_after: 0.46,
            adjusted: true,
            confidence: 0.63,
        };

        let display = report.format_display();
        assert!(display.contains("src/a.rs (4 rejections)"));
        assert!(display.contains("src/b.rs (5 rejections)"));
        assert!(display.contains("src/c.rs (10 rejections)"));
    }

    #[tokio::test]
    async fn analyze_returns_no_adjustment_when_no_rejections_exist() {
        let temp_dir = TempDir::new().unwrap();
        let indexer = build_indexer(&temp_dir).await;
        let calibrator = build_calibrator();
        let integrator = PolicyIntegrator::new(indexer, Arc::clone(&calibrator));

        let report = integrator.analyze_and_adjust().await.unwrap();

        assert_eq!(report.rejections_analyzed, 0);
        assert!(report.files_with_high_rejections.is_empty());
        assert!(!report.adjusted);
        assert_eq!(report.confidence, 0.0);
        assert_eq!(report.tau_before, report.tau_after);
    }

    #[tokio::test]
    async fn analyze_returns_no_adjustment_when_rejections_below_threshold() {
        let temp_dir = TempDir::new().unwrap();
        let indexer = build_indexer(&temp_dir).await;
        let calibrator = build_calibrator();
        let integrator = PolicyIntegrator::new(Arc::clone(&indexer), Arc::clone(&calibrator));

        let now = now_secs();
        let rejection = make_rejection("src/main.rs", now);
        indexer.index(rejection).await.unwrap();

        let report = integrator.analyze_and_adjust().await.unwrap();

        assert_eq!(report.rejections_analyzed, 1);
        assert!(
            report.files_with_high_rejections.is_empty(),
            "One rejection should not trigger adjustment"
        );
        assert!(!report.adjusted);
        assert_eq!(report.tau_before, report.tau_after);
    }

    #[tokio::test]
    async fn analyze_triggers_adjustment_when_file_exceeds_threshold() {
        let temp_dir = TempDir::new().unwrap();
        let indexer = build_indexer(&temp_dir).await;
        let calibrator = build_calibrator();
        let integrator = PolicyIntegrator::new(Arc::clone(&indexer), Arc::clone(&calibrator));

        let now = now_secs();
        for _ in 0..REJECTION_THRESHOLD {
            let rejection = make_rejection("src/auth.rs", now);
            indexer.index(rejection).await.unwrap();
        }

        let report = integrator.analyze_and_adjust().await.unwrap();

        assert_eq!(report.rejections_analyzed, REJECTION_THRESHOLD);
        assert_eq!(
            report.files_with_high_rejections.len(),
            1,
            "Exactly one file should exceed the threshold"
        );
        assert_eq!(
            report.files_with_high_rejections.get("src/auth.rs"),
            Some(&REJECTION_THRESHOLD)
        );
        assert!(report.adjusted, "Tau should move after threshold is crossed");
        assert!(report.tau_after >= report.tau_before);
        assert!(report.confidence > 0.0);
    }

    #[tokio::test]
    async fn analyze_ignores_rejections_outside_analysis_window() {
        let temp_dir = TempDir::new().unwrap();
        let indexer = build_indexer(&temp_dir).await;
        let calibrator = build_calibrator();
        let integrator = PolicyIntegrator::new(Arc::clone(&indexer), Arc::clone(&calibrator));

        let now = now_secs();
        let old_cutoff = now - (ANALYSIS_WINDOW_DAYS * 86400) - 86400;

        for _ in 0..REJECTION_THRESHOLD + 2 {
            let rejection = make_rejection("src/old_file.rs", old_cutoff);
            indexer.index(rejection).await.unwrap();
        }

        let report = integrator.analyze_and_adjust().await.unwrap();

        assert_eq!(
            report.rejections_analyzed, 0,
            "Old rejections should be filtered out"
        );
        assert!(!report.adjusted);
    }

    #[tokio::test]
    async fn analyze_only_counts_rejected_change_kind() {
        let temp_dir = TempDir::new().unwrap();
        let indexer = build_indexer(&temp_dir).await;
        let calibrator = build_calibrator();
        let integrator = PolicyIntegrator::new(Arc::clone(&indexer), Arc::clone(&calibrator));

        let now = now_secs();

        let mut scope = MemoryScope::default();
        scope.file_paths.push(PathBuf::from("src/main.rs"));
        let mut note = MemoryEntry::from_note(
            "User preference note".to_string(),
            "default",
            scope,
            MemoryPriority::Normal,
            vec![],
            None,
        );
        note.embedding = Some(vec![0.1; DUMMY_DIM]);
        indexer.index(note).await.unwrap();

        for _ in 0..REJECTION_THRESHOLD {
            let rejection = make_rejection("src/main.rs", now);
            indexer.index(rejection).await.unwrap();
        }

        let report = integrator.analyze_and_adjust().await.unwrap();

        assert_eq!(
            report.rejections_analyzed, REJECTION_THRESHOLD,
            "Only rejections should be counted, not notes"
        );
    }

    #[tokio::test]
    async fn analyze_aggregates_rejections_across_multiple_files() {
        let temp_dir = TempDir::new().unwrap();
        let indexer = build_indexer(&temp_dir).await;
        let calibrator = build_calibrator();
        let integrator = PolicyIntegrator::new(Arc::clone(&indexer), Arc::clone(&calibrator));

        let now = now_secs();

        for _ in 0..REJECTION_THRESHOLD {
            indexer
                .index(make_rejection("src/auth.rs", now))
                .await
                .unwrap();
        }
        for _ in 0..REJECTION_THRESHOLD + 1 {
            indexer
                .index(make_rejection("src/db.rs", now))
                .await
                .unwrap();
        }
        for _ in 0..2 {
            indexer
                .index(make_rejection("src/low_rejection.rs", now))
                .await
                .unwrap();
        }

        let report = integrator.analyze_and_adjust().await.unwrap();

        assert_eq!(
            report.rejections_analyzed,
            REJECTION_THRESHOLD + (REJECTION_THRESHOLD + 1) + 2
        );
        assert_eq!(report.files_with_high_rejections.len(), 2);
        assert_eq!(
            report.files_with_high_rejections.get("src/auth.rs"),
            Some(&REJECTION_THRESHOLD)
        );
        assert_eq!(
            report.files_with_high_rejections.get("src/db.rs"),
            Some(&(REJECTION_THRESHOLD + 1))
        );
        assert!(
            !report.files_with_high_rejections.contains_key("src/low_rejection.rs"),
            "File with only 2 rejections should not appear"
        );
        assert!(report.adjusted);
    }

    #[tokio::test]
    async fn current_tau_delegates_to_calibrator() {
        let temp_dir = TempDir::new().unwrap();
        let indexer = build_indexer(&temp_dir).await;
        let calibrator = build_calibrator();
        let integrator = PolicyIntegrator::new(indexer, Arc::clone(&calibrator));

        assert_eq!(integrator.current_tau(), calibrator.get_adaptive_tau());
    }

    #[tokio::test]
    async fn analyze_scales_adjustments_proportionally_to_rejection_count() {
        let temp_dir = TempDir::new().unwrap();
        let indexer_a = build_indexer(&temp_dir).await;
        let calibrator_a = build_calibrator();
        let integrator_a = PolicyIntegrator::new(Arc::clone(&indexer_a), Arc::clone(&calibrator_a));

        let now = now_secs();
        for _ in 0..REJECTION_THRESHOLD {
            indexer_a
                .index(make_rejection("src/auth.rs", now))
                .await
                .unwrap();
        }
        let report_a = integrator_a.analyze_and_adjust().await.unwrap();

        let temp_dir_b = TempDir::new().unwrap();
        let indexer_b = build_indexer(&temp_dir_b).await;
        let calibrator_b = build_calibrator();
        let integrator_b = PolicyIntegrator::new(Arc::clone(&indexer_b), Arc::clone(&calibrator_b));

        for _ in 0..REJECTION_THRESHOLD * 3 {
            indexer_b
                .index(make_rejection("src/auth.rs", now))
                .await
                .unwrap();
        }
        let report_b = integrator_b.analyze_and_adjust().await.unwrap();

        assert!(
            report_b.tau_after - report_b.tau_before
                >= report_a.tau_after - report_a.tau_before,
            "More rejections should produce at least as much tau movement"
        );
    }

    #[tokio::test]
    async fn analyze_excludes_inactive_rejections() {
        let temp_dir = TempDir::new().unwrap();
        let indexer = build_indexer(&temp_dir).await;
        let calibrator = build_calibrator();
        let integrator = PolicyIntegrator::new(Arc::clone(&indexer), Arc::clone(&calibrator));

        let now = now_secs();
        for _ in 0..REJECTION_THRESHOLD + 2 {
            let mut rejection = make_rejection("src/ghost.rs", now);
            rejection.active = false;
            indexer.index(rejection).await.unwrap();
        }

        let report = integrator.analyze_and_adjust().await.unwrap();
        assert_eq!(
            report.rejections_analyzed, 0,
            "inactive rejections must not count toward the analysis"
        );
        assert!(!report.adjusted);
    }

    #[tokio::test]
    async fn analyze_filters_mixed_rejection_counts_correctly() {
        let temp_dir = TempDir::new().unwrap();
        let indexer = build_indexer(&temp_dir).await;
        let calibrator = build_calibrator();
        let integrator = PolicyIntegrator::new(Arc::clone(&indexer), Arc::clone(&calibrator));

        let now = now_secs();

        // File A: 4 rejections (crosses threshold)
        for _ in 0..4 {
            indexer.index(make_rejection("src/a.rs", now)).await.unwrap();
        }
        // File B: 1 rejection (below threshold)
        indexer.index(make_rejection("src/b.rs", now)).await.unwrap();
        // File C: exactly at threshold
        for _ in 0..REJECTION_THRESHOLD {
            indexer.index(make_rejection("src/c.rs", now)).await.unwrap();
        }

        let report = integrator.analyze_and_adjust().await.unwrap();

        assert_eq!(report.rejections_analyzed, 4 + 1 + REJECTION_THRESHOLD);
        assert_eq!(report.files_with_high_rejections.len(), 2);
        assert!(report.files_with_high_rejections.contains_key("src/a.rs"));
        assert!(report.files_with_high_rejections.contains_key("src/c.rs"));
        assert!(
            !report.files_with_high_rejections.contains_key("src/b.rs"),
            "file below threshold must not appear"
        );
    }
}
