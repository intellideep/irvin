//! Iteration evaluation with weighted composite scoring.
//!
//! This module implements the evaluation phase of each autonomous loop
//! iteration. After task execution completes, the evaluator measures four
//! independent quality signals and combines them into a single 0-to-100
//! score that the orchestrator compares against the configured threshold to
//! decide whether the loop has converged.
//!
//! The four signals and their weights are: verification (40%), which runs
//! the project test suite inside a sandbox; integrity (30%), which measures
//! semantic preservation of file contents against the loop goal using the
//! DeBERTa verifier; coverage (15%), which estimates how many code-graph
//! files relevant to the goal were actually touched; and diff consistency
//! (15%), which checks for whitespace errors via git. Each signal produces
//! a normalised 0-to-100 value, the weighted sum is rounded and clamped,
//! and the result is returned together with actionable recommendations for
//! the next iteration.

use super::types::{IterationEvaluation, LoopState, TaskOutcome};
use irvin_core::{BlockType, MessageBlock, Result};
use irvin_graph::CodeGraph;
use irvin_pipeline::IntegrityVerifierWrapper;
use irvin_sandbox::{SandboxConfig, SandboxExecutor};
use std::path::Path;
use std::sync::Arc;
use tracing::{debug, error, info, warn};

const W_VERIFICATION: f32 = 0.40;
const W_INTEGRITY: f32 = 0.30;
const W_COVERAGE: f32 = 0.15;
const W_CONSISTENCY: f32 = 0.15;

const MAX_INTEGRITY_FILES: usize = 10;
const MAX_CONTENT_BYTES: usize = 4000;
const MAX_COVERAGE_KEYWORDS: usize = 5;
const MIN_KEYWORD_LEN: usize = 3;
const VERIFICATION_TIMEOUT_SECS: u64 = 300;
const VERIFICATION_MAX_MEMORY: u64 = 2 * 1024 * 1024 * 1024;
const VERIFICATION_MAX_PROCESSES: u64 = 64;

/// Stateless evaluator that scores a completed loop iteration across four
/// quality dimensions and produces an IterationEvaluation consumed by the
/// orchestrator. All methods are associated functions because the evaluator
/// carries no state between invocations.
#[derive(Debug)]
pub struct ResultEvaluator;

impl ResultEvaluator {
    /// Runs the full evaluation pipeline for a single iteration.
    ///
    /// The method executes the verification command inside a sandbox when
    /// one is configured, computes a semantic integrity score for every
    /// modified file against the loop goal, estimates goal-relevant file
    /// coverage through the code graph, and checks the working tree for
    /// whitespace inconsistencies. The four normalised scores are combined
    /// with fixed weights into a composite 0-to-100 value. A list of
    /// human-readable recommendations is attached for the next iteration.
    pub async fn evaluate(
        state: &LoopState,
        outcomes: &[TaskOutcome],
        code_graph: &Arc<CodeGraph>,
        verifier: &IntegrityVerifierWrapper,
        workspace_path: &Path,
        verify_command: Option<&str>,
        sandbox_subsystem: &irvin_config::SandboxSubsystemConfig,
    ) -> Result<IterationEvaluation> {
        info!(loop_id = %state.id, iteration = state.current_iteration + 1, "Evaluating");

        let (verification_passed, _verification_output) =
            Self::run_verification(verify_command, workspace_path, sandbox_subsystem).await;

        let files_modified: Vec<_> = outcomes
            .iter()
            .flat_map(|o| o.files_changed.clone())
            .collect();

        let integrity_score =
            Self::compute_integrity(state, &files_modified, verifier).await;
        let coverage_score =
            Self::compute_coverage(&files_modified, code_graph, &state.goal).await;
        let diff_consistency = Self::check_diff_consistency(workspace_path).await;

        let v_score: f32 = if verification_passed { 100.0 } else { 0.0 };
        let i_score = integrity_score * 100.0;
        let c_score: f32 = if diff_consistency { 100.0 } else { 0.0 };

        let composite = (v_score * W_VERIFICATION)
            + (i_score * W_INTEGRITY)
            + (coverage_score as f32 * W_COVERAGE)
            + (c_score * W_CONSISTENCY);
        let score = composite.round().clamp(0.0, 100.0) as u8;

        let recommendations = Self::build_recommendations(
            verification_passed,
            integrity_score,
            coverage_score,
            diff_consistency,
            outcomes,
        );
        let summary = format!(
            "Score: {}/100 (verify={}%, integrity={:.0}%, coverage={}%, consistency={}%)",
            score, v_score as u8, i_score, coverage_score, c_score as u8
        );

        Ok(IterationEvaluation {
            score,
            verification_passed,
            integrity_score,
            files_modified,
            coverage_score,
            diff_consistency,
            summary,
            recommendations,
        })
    }

    /// Executes the verification command inside a Linux namespace sandbox.
    ///
    /// When no command is supplied the method returns success immediately,
    /// allowing the loop to converge on integrity and coverage alone. The
    /// sandbox restricts memory, process count, and network access so that
    /// a misbehaving test suite cannot affect the host. A timeout of 300
    /// seconds is enforced; exceeding it or being killed by the seccomp
    /// filter counts as a verification failure. Isolation flags come from
    /// the canonical sandbox subsystem passed in by the caller.
    async fn run_verification(
        cmd: Option<&str>,
        cwd: &Path,
        sandbox_subsystem: &irvin_config::SandboxSubsystemConfig,
    ) -> (bool, String) {
        let effective_cmd = match cmd {
            Some(c) if !c.trim().is_empty() => c.to_string(),
            _ => match irvin_workspace::detect_verify_command(cwd).await {
                Some(detected) => detected,
                None => {
                    let fallback =
                        irvin_config::HealerSubsystemConfig::default().verify_command;
                    debug!(
                        fallback = %fallback,
                        "No verify command configured; using healer subsystem default"
                    );
                    fallback
                }
            },
        };
        let cmd = effective_cmd.as_str();

        debug!("Running sandboxed verification: {}", cmd);

        let mut sandbox_config =
            SandboxConfig::from_subsystem_config(cwd.to_path_buf(), sandbox_subsystem);
        sandbox_config.max_memory = VERIFICATION_MAX_MEMORY;
        sandbox_config.max_cpu_time = VERIFICATION_TIMEOUT_SECS;
        sandbox_config.max_processes = VERIFICATION_MAX_PROCESSES;
        sandbox_config.allow_network = false;
        sandbox_config.mount_system_bins = true;
        sandbox_config.allowed_hosts = Vec::new();

        let sandbox = SandboxExecutor::new(sandbox_config);

        match sandbox.execute(cmd, VERIFICATION_TIMEOUT_SECS).await {
            Ok(output) => {
                let combined = if output.stderr.is_empty() {
                    output.stdout
                } else {
                    format!("{}\n{}", output.stdout, output.stderr)
                };

                if output.timed_out {
                    warn!(
                        "Verification command timed out after {}s",
                        output.duration_ms / 1000
                    );
                    return (
                        false,
                        format!("Command timed out after {}ms", output.duration_ms),
                    );
                }

                if output.seccomp_killed {
                    warn!("Verification command killed by seccomp filter");
                    return (false, "Command blocked by security policy".into());
                }

                (output.exit_code == 0, combined)
            }
            Err(e) => {
                error!("Sandbox execution failed: {}", e);
                (false, format!("Sandbox error: {}", e))
            }
        }
    }

    /// Computes a semantic integrity score for modified files.
    ///
    /// For each modified file the method builds a pair of message blocks:
    /// a synthetic original representation containing only the file path and
    /// the loop goal, and a compressed representation containing the actual
    /// file content truncated to a safe byte boundary. The pair is fed to
    /// the DeBERTa integrity verifier which returns a 0-to-1 similarity.
    /// When no files can be read the method falls back to the historical
    /// average integrity, or 1.0 when no history exists.
    async fn compute_integrity(
        state: &LoopState,
        files: &[std::path::PathBuf],
        verifier: &IntegrityVerifierWrapper,
    ) -> f32 {
        let mut orig_blocks: Vec<MessageBlock> = Vec::new();
        let mut comp_blocks: Vec<MessageBlock> = Vec::new();

        for file in files.iter().take(MAX_INTEGRITY_FILES) {
            if let Ok(content) = tokio::fs::read_to_string(file).await {
                let path_str = file.display().to_string();
                orig_blocks.push(MessageBlock::new(
                    "system".into(),
                    format!("File: {}\nGoal: {}", path_str, state.goal),
                    BlockType::System,
                ));
                let truncated = safe_truncate(&content, MAX_CONTENT_BYTES);
                comp_blocks.push(MessageBlock::new(
                    "system".into(),
                    format!("File: {}\n{}", path_str, truncated),
                    BlockType::System,
                ));
            }
        }

        if orig_blocks.is_empty() {
            return if state.history.is_empty() {
                1.0
            } else {
                state.avg_integrity()
            };
        }

        match verifier.verify(&orig_blocks, &comp_blocks).await {
            Ok(s) => s,
            Err(e) => {
                warn!("Integrity verification failed: {}", e);
                0.8
            }
        }
    }

    /// Estimates how many goal-relevant files were actually modified.
    ///
    /// The method extracts up to five keywords of at least three characters
    /// from the loop goal, queries the code graph for files associated with
    /// each keyword, and then measures what fraction of those files appear
    /// in the set of modified files. An empty relevant set yields a perfect
    /// score because there is nothing to cover.
    async fn compute_coverage(
        files_modified: &[std::path::PathBuf],
        graph: &Arc<CodeGraph>,
        goal: &str,
    ) -> u8 {
        let keywords: Vec<&str> = goal
            .split_whitespace()
            .filter(|w| w.len() >= MIN_KEYWORD_LEN)
            .take(MAX_COVERAGE_KEYWORDS)
            .collect();

        let mut relevant = std::collections::HashSet::new();
        for kw in keywords {
            if let Ok(sub) = graph
                .get_relevant_subgraph(&[kw.to_string()], 1, false)
                .await
            {
                for idx in sub.node_indices() {
                    let node = &sub[idx];
                    if !node.file_path.is_empty() {
                        relevant.insert(node.file_path.clone());
                    }
                }
            }
        }

        if relevant.is_empty() {
            return 100;
        }

        let modified_set: std::collections::HashSet<String> = files_modified
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        let covered = relevant.iter().filter(|f| modified_set.contains(*f)).count();
        ((covered as f32 / relevant.len() as f32) * 100.0)
            .round()
            .clamp(0.0, 100.0) as u8
    }

    /// Checks the working tree for whitespace errors using git diff --check.
    ///
    /// The command is executed asynchronously to avoid blocking the tokio
    /// runtime. When git is unavailable or the directory is not a
    /// repository the check is treated as passing so that evaluation can
    /// proceed on projects without version control.
    async fn check_diff_consistency(cwd: &Path) -> bool {
        if !cwd.exists() {
            return true;
        }

        let output = match tokio::process::Command::new("git")
            .args(["diff", "--check"])
            .current_dir(cwd)
            .output()
            .await
        {
            Ok(out) => out,
            Err(_) => return true,
        };

        if output.status.success() {
            return true;
        }

        if !output.stderr.is_empty() {
            return true;
        }

        if output.stdout.is_empty() {
            return true;
        }

        false
    }

    /// Produces a list of actionable recommendations for the next iteration.
    ///
    /// Each recommendation corresponds to a quality signal that fell below
    /// its acceptable threshold. When every signal is healthy the method
    /// returns a single entry indicating that the loop should finalise.
    fn build_recommendations(
        v: bool,
        i: f32,
        c: u8,
        d: bool,
        outcomes: &[TaskOutcome],
    ) -> Vec<String> {
        let mut r = Vec::new();
        if !v {
            r.push("Fix failing tests/lints".into());
        }
        if i < 0.8 {
            r.push(format!("Improve integrity ({:.0}%)", i * 100.0));
        }
        if c < 50 {
            r.push(format!("Increase coverage ({}%)", c));
        }
        if !d {
            r.push("Fix diff whitespace issues".into());
        }
        let failed = outcomes.iter().filter(|o| !o.success).count();
        if failed > 0 {
            r.push(format!("Resolve {} failed tasks", failed));
        }
        if r.is_empty() {
            r.push("All metrics good \u{2014} finalize".into());
        }
        r
    }
}

/// Truncates a string at the largest character boundary that does not
/// exceed max_bytes. This prevents panics when the byte limit falls in
/// the middle of a multi-byte UTF-8 sequence.
fn safe_truncate(content: &str, max_bytes: usize) -> &str {
    if content.len() <= max_bytes {
        return content;
    }
    let mut end = max_bytes;
    while end > 0 && !content.is_char_boundary(end) {
        end -= 1;
    }
    &content[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn make_outcome(success: bool, files: Vec<PathBuf>) -> TaskOutcome {
        if success {
            TaskOutcome::success(
                "task-1".to_string(),
                "done".to_string(),
                100,
                files,
            )
        } else {
            TaskOutcome::failure("task-1".to_string(), "failed".to_string(), 100)
        }
    }

    fn make_loop_state(goal: &str) -> LoopState {
        LoopState::new(
            goal.to_string(),
            crate::types::LoopConfig::default(),
            PathBuf::from("/tmp/test"),
        )
    }

    mod safe_truncate {
        use super::*;

        #[test]
        fn returns_full_string_when_within_limit() {
            let input = "hello world";
            assert_eq!(safe_truncate(input, 100), "hello world");
        }

        #[test]
        fn truncates_ascii_at_exact_boundary() {
            let input = "abcdefghij";
            assert_eq!(safe_truncate(input, 5), "abcde");
        }

        #[test]
        fn does_not_split_multibyte_character() {
            let input = "héllo wörld";
            let truncated = safe_truncate(input, 4);
            assert!(truncated.is_char_boundary(truncated.len()));
            assert!(truncated.len() <= 4);
        }

        #[test]
        fn handles_empty_string() {
            assert_eq!(safe_truncate("", 100), "");
        }

        #[test]
        fn handles_zero_limit() {
            assert_eq!(safe_truncate("hello", 0), "");
        }

        #[test]
        fn handles_emoji_sequences() {
            let input = "\u{1F600}\u{1F601}\u{1F602}";
            let truncated = safe_truncate(input, 5);
            assert!(truncated.len() <= 5);
            assert!(truncated.is_char_boundary(truncated.len()));
        }

        #[test]
        fn handles_limit_equal_to_length() {
            let input = "exact";
            assert_eq!(safe_truncate(input, 5), "exact");
        }

        #[test]
        fn handles_cjk_characters() {
            let input = "\u{4F60}\u{597D}\u{4E16}\u{754C}";
            let truncated = safe_truncate(input, 7);
            assert!(truncated.len() <= 7);
            assert!(truncated.is_char_boundary(truncated.len()));
        }
    }

    mod build_recommendations {
        use super::*;

        #[test]
        fn returns_finalize_when_all_metrics_pass() {
            let outcomes = vec![make_outcome(true, vec![])];
            let recs = ResultEvaluator::build_recommendations(true, 0.95, 80, true, &outcomes);
            assert_eq!(recs.len(), 1);
            assert!(recs[0].contains("finalize"));
        }

        #[test]
        fn flags_failing_verification() {
            let recs = ResultEvaluator::build_recommendations(false, 0.95, 80, true, &[]);
            assert!(recs.iter().any(|r| r.contains("Fix failing tests")));
        }

        #[test]
        fn flags_low_integrity() {
            let recs = ResultEvaluator::build_recommendations(true, 0.5, 80, true, &[]);
            assert!(recs.iter().any(|r| r.contains("Improve integrity")));
            assert!(recs.iter().any(|r| r.contains("50%")));
        }

        #[test]
        fn does_not_flag_integrity_at_threshold() {
            let recs = ResultEvaluator::build_recommendations(true, 0.8, 80, true, &[]);
            assert!(!recs.iter().any(|r| r.contains("integrity")));
        }

        #[test]
        fn flags_low_coverage() {
            let recs = ResultEvaluator::build_recommendations(true, 0.95, 30, true, &[]);
            assert!(recs.iter().any(|r| r.contains("Increase coverage")));
            assert!(recs.iter().any(|r| r.contains("30%")));
        }

        #[test]
        fn does_not_flag_coverage_at_threshold() {
            let recs = ResultEvaluator::build_recommendations(true, 0.95, 50, true, &[]);
            assert!(!recs.iter().any(|r| r.contains("coverage")));
        }

        #[test]
        fn flags_whitespace_issues() {
            let recs = ResultEvaluator::build_recommendations(true, 0.95, 80, false, &[]);
            assert!(recs.iter().any(|r| r.contains("whitespace")));
        }

        #[test]
        fn counts_failed_tasks() {
            let outcomes = vec![
                make_outcome(false, vec![]),
                make_outcome(false, vec![]),
                make_outcome(true, vec![]),
            ];
            let recs = ResultEvaluator::build_recommendations(true, 0.95, 80, true, &outcomes);
            assert!(recs.iter().any(|r| r.contains("Resolve 2 failed tasks")));
        }

        #[test]
        fn does_not_flag_failed_tasks_when_none_failed() {
            let outcomes = vec![make_outcome(true, vec![])];
            let recs = ResultEvaluator::build_recommendations(true, 0.95, 80, true, &outcomes);
            assert!(!recs.iter().any(|r| r.contains("failed tasks")));
        }

        #[test]
        fn accumulates_multiple_recommendations() {
            let outcomes = vec![make_outcome(false, vec![])];
            let recs = ResultEvaluator::build_recommendations(false, 0.5, 20, false, &outcomes);
            assert!(recs.len() >= 4);
        }

        #[test]
        fn handles_empty_outcomes() {
            let recs = ResultEvaluator::build_recommendations(true, 0.95, 80, true, &[]);
            assert_eq!(recs.len(), 1);
            assert!(recs[0].contains("finalize"));
        }
    }

    mod composite_scoring {
        use super::*;

        #[test]
        fn perfect_scores_yield_100() {
            let composite = (100.0 * W_VERIFICATION)
                + (100.0 * W_INTEGRITY)
                + (100.0 * W_COVERAGE)
                + (100.0 * W_CONSISTENCY);
            let score = composite.round().clamp(0.0, 100.0) as u8;
            assert_eq!(score, 100);
        }

        #[test]
        fn zero_scores_yield_0() {
            let composite = (0.0 * W_VERIFICATION)
                + (0.0 * W_INTEGRITY)
                + (0.0 * W_COVERAGE)
                + (0.0 * W_CONSISTENCY);
            let score = composite.round().clamp(0.0, 100.0) as u8;
            assert_eq!(score, 0);
        }

        #[test]
        fn weights_sum_to_one() {
            let total = W_VERIFICATION + W_INTEGRITY + W_COVERAGE + W_CONSISTENCY;
            assert!((total - 1.0).abs() < f32::EPSILON);
        }

        #[test]
        fn verification_failure_caps_score_at_60() {
            let composite = (0.0 * W_VERIFICATION)
                + (100.0 * W_INTEGRITY)
                + (100.0 * W_COVERAGE)
                + (100.0 * W_CONSISTENCY);
            let score = composite.round().clamp(0.0, 100.0) as u8;
            assert_eq!(score, 60);
        }

        #[test]
        fn verification_pass_with_zero_others_yields_40() {
            let composite = (100.0 * W_VERIFICATION)
                + (0.0 * W_INTEGRITY)
                + (0.0 * W_COVERAGE)
                + (0.0 * W_CONSISTENCY);
            let score = composite.round().clamp(0.0, 100.0) as u8;
            assert_eq!(score, 40);
        }

        #[test]
        fn half_integrity_contributes_15_points() {
            let composite = (100.0 * W_VERIFICATION)
                + (50.0 * W_INTEGRITY)
                + (100.0 * W_COVERAGE)
                + (100.0 * W_CONSISTENCY);
            let score = composite.round().clamp(0.0, 100.0) as u8;
            assert_eq!(score, 85);
        }

        #[test]
        fn score_never_exceeds_100() {
            let composite = (100.0 * W_VERIFICATION)
                + (100.0 * W_INTEGRITY)
                + (100.0 * W_COVERAGE)
                + (100.0 * W_CONSISTENCY)
                + 50.0;
            let score = composite.round().clamp(0.0, 100.0) as u8;
            assert_eq!(score, 100);
        }

        #[test]
        fn score_never_goes_below_0() {
            let composite: f32 = -10.0;
            let score = composite.round().clamp(0.0, 100.0) as u8;
            assert_eq!(score, 0);
        }
    }

    mod check_diff_consistency {
        use super::*;

        #[tokio::test]
        async fn returns_true_when_git_is_unavailable() {
            let tmp = tempfile::tempdir().expect("tempdir");
            let result = ResultEvaluator::check_diff_consistency(tmp.path()).await;
            assert!(result);
        }

        #[tokio::test]
        async fn returns_true_for_nonexistent_directory() {
            let result =
                ResultEvaluator::check_diff_consistency(Path::new("/nonexistent_dir_xyz")).await;
            assert!(result);
        }

        #[tokio::test]
        async fn returns_true_for_clean_git_repo() {
            let tmp = tempfile::tempdir().expect("tempdir");
            let init = tokio::process::Command::new("git")
                .args(["init"])
                .current_dir(tmp.path())
                .output()
                .await;
            if init.is_err() || !init.unwrap().status.success() {
                return;
            }
            let result = ResultEvaluator::check_diff_consistency(tmp.path()).await;
            assert!(result);
        }
    }

    mod run_verification {
        use super::*;

        #[tokio::test]
        async fn falls_back_and_fails_in_empty_dir_when_no_command_provided() {
            let tmp = tempfile::tempdir().expect("tempdir");
            let (passed, msg) = ResultEvaluator::run_verification(
                None,
                tmp.path(),
                &irvin_config::SandboxSubsystemConfig::default()
            ).await;
            // When no command is provided, the evaluator falls back to the healer
            // subsystem default and runs it through the sandbox. In an empty temp
            // directory the fallback command will fail, so passed should be false.
            assert!(
                !passed,
                "Verification should fail in empty temp dir, msg: {}",
                msg
            );
        }
    }

    mod compute_coverage {
        use super::*;
        use irvin_storage::MemoryBackend;

        async fn make_empty_graph() -> Arc<CodeGraph> {
            let storage: Arc<dyn irvin_core::traits::StorageBackend> =
                Arc::new(MemoryBackend::new("test_evaluator"));
            Arc::new(
                CodeGraph::new(storage, PathBuf::from("/tmp/test"), "test_evaluator")
                    .await
                    .expect("code graph creation must succeed"),
            )
        }

        #[tokio::test]
        async fn returns_100_when_no_relevant_files_found() {
            let graph = make_empty_graph().await;
            let files = vec![PathBuf::from("src/main.rs")];
            let score =
                ResultEvaluator::compute_coverage(&files, &graph, "implement authentication").await;
            assert_eq!(score, 100);
        }

        #[tokio::test]
        async fn returns_100_when_goal_has_no_keywords() {
            let graph = make_empty_graph().await;
            let files = vec![PathBuf::from("src/main.rs")];
            let score = ResultEvaluator::compute_coverage(&files, &graph, "hi").await;
            assert_eq!(score, 100);
        }

        #[tokio::test]
        async fn returns_100_when_files_modified_is_empty_and_graph_empty() {
            let graph = make_empty_graph().await;
            let score =
                ResultEvaluator::compute_coverage(&[], &graph, "implement authentication").await;
            assert_eq!(score, 100);
        }

        #[tokio::test]
        async fn filters_short_keywords() {
            let graph = make_empty_graph().await;
            let files = vec![];
            let score = ResultEvaluator::compute_coverage(&files, &graph, "ab cd ef").await;
            assert_eq!(score, 100);
        }

        #[tokio::test]
        async fn limits_keywords_to_five() {
            let graph = make_empty_graph().await;
            let files = vec![];
            let goal = "alpha beta gamma delta epsilon zeta eta theta";
            let score = ResultEvaluator::compute_coverage(&files, &graph, goal).await;
            assert_eq!(score, 100);
        }
    }

    mod compute_integrity_fallback {
        use super::*;
        use irvin_inference::{InferenceConfig, OnnxEngine};

        #[tokio::test]
        async fn returns_1_when_no_files_and_no_history() {
            let state = make_loop_state("test goal");
            // No models are loaded eagerly, so a default-configured engine
            // is enough to build the wrapper for this fallback path.
            let engine = Arc::new(
                OnnxEngine::new(InferenceConfig::default())
                    .await
                    .expect("failed to create OnnxEngine for test"),
            );
            let verifier = IntegrityVerifierWrapper::new(engine);
            let score = ResultEvaluator::compute_integrity(&state, &[], &verifier).await;
            assert!((score - 1.0).abs() < f32::EPSILON);
        }
    }

    mod constants {
        use super::*;

        #[test]
        fn weights_are_positive() {
            assert!(W_VERIFICATION > 0.0);
            assert!(W_INTEGRITY > 0.0);
            assert!(W_COVERAGE > 0.0);
            assert!(W_CONSISTENCY > 0.0);
        }

        #[test]
        fn max_integrity_files_is_reasonable() {
            assert!(MAX_INTEGRITY_FILES > 0);
            assert!(MAX_INTEGRITY_FILES <= 50);
        }

        #[test]
        fn max_content_bytes_is_positive() {
            assert!(MAX_CONTENT_BYTES > 0);
        }

        #[test]
        fn verification_timeout_is_positive() {
            assert!(VERIFICATION_TIMEOUT_SECS > 0);
        }

        #[test]
        fn verification_max_memory_is_at_least_1gb() {
            assert!(VERIFICATION_MAX_MEMORY >= 1024 * 1024 * 1024);
        }

        #[test]
        fn min_keyword_len_is_at_least_2() {
            assert!(MIN_KEYWORD_LEN >= 2);
        }
    }
}
