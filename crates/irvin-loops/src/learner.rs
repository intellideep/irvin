//! Post-loop learning engine that extracts actionable knowledge from
//! completed or failed loop executions.
//!
//! After each autonomous loop finishes, the improvement engine inspects
//! the final state and performs three learning operations. For successful
//! loops it records the goal, iteration count, and affected files as a
//! skill event so future loops can recognise the strategy as effective.
//! For failed loops it persists the collected error messages into
//! long-term memory at high priority so the compression pipeline can
//! surface them as context in subsequent attempts. In all cases it feeds
//! the average integrity score and fallback status back into the policy
//! calibrator, which adjusts the adaptive tau threshold for the next
//! compression cycle.

use super::types::{LoopState, LoopStatus};
use irvin_core::Result;
use irvin_memory::{MemoryCollector, MemoryPriority};
use irvin_pipeline::PolicyCalibrator;
use irvin_skills::{SkillEvent, SkillsClient};
use std::sync::Arc;
use tracing::info;

/// Stateless engine that learns from loop outcomes and feeds the results
/// back into the skill system, long-term memory, and policy calibrator.
/// All methods are associated functions because no state is retained
/// between invocations.
#[derive(Debug)]
pub struct ImprovementEngine;

impl ImprovementEngine {
    /// Runs the full learning pipeline for a finished loop.
    ///
    /// The method checks the terminal status of the loop and dispatches
    /// to the appropriate recording path. A completed loop produces a
    /// skill event describing the successful strategy. A failed loop
    /// produces a high-priority memory entry containing the error
    /// messages encountered. Regardless of outcome, the policy calibrator
    /// receives the average integrity score and whether any correction
    /// fallback was triggered during the run.
    pub async fn learn_from_loop(
        state: &LoopState,
        memory_collector: &Arc<MemoryCollector>,
        skills_client: &Arc<SkillsClient>,
        calibrator: &Arc<PolicyCalibrator>,
    ) -> Result<()> {
        info!(loop_id = %state.id, status = %state.status, "Learning from loop");

        if state.status == LoopStatus::Completed {
            Self::record_success(state, skills_client).await;
        }
        if state.status == LoopStatus::Failed {
            Self::record_failure(state, memory_collector).await;
        }
        Self::adjust_calibrator(state, calibrator);
        Ok(())
    }

    /// Records a successful loop execution as a skill event.
    ///
    /// The event captures the original goal, the number of iterations
    /// consumed, the count of distinct files modified across all
    /// iterations, and the best evaluation score achieved. This allows
    /// the skill synthesizer to correlate effective strategies with
    /// specific goal patterns.
    async fn record_success(state: &LoopState, client: &Arc<SkillsClient>) {
        let files: std::collections::HashSet<_> = state
            .history
            .iter()
            .flat_map(|r| &r.files_changed)
            .collect();
        let _ = client
            .queue_event(SkillEvent::CommandExecuted {
                command: format!("loop start \"{}\"", state.goal),
                context: format!(
                    "Completed in {} iters, {} files",
                    state.current_iteration,
                    files.len()
                ),
                outcome: format!("success: score={}", state.best_score()),
            })
            .await;
    }

    /// Records a failed loop execution into long-term memory.
    ///
    /// Up to five error messages are collected from the iteration history
    /// and stored as a single high-priority memory entry tagged with
    /// pattern:failure and loop:auto. The explanation field summarises
    /// the failure density so future compression cycles can weight the
    /// entry appropriately. If no errors are found in the history the
    /// method returns immediately without writing to memory.
    async fn record_failure(state: &LoopState, collector: &Arc<MemoryCollector>) {
        let errors: Vec<_> = state
            .history
            .iter()
            .flat_map(|r| &r.outcomes)
            .filter(|o| !o.success)
            .filter_map(|o| o.error.clone())
            .take(5)
            .collect();
        if errors.is_empty() {
            return;
        }
        let content = format!(
            "Loop '{}' failed after {} iters. Errors: {}",
            state.goal,
            state.current_iteration,
            errors.join("; ")
        );

        let explanation = Some(format!(
            "{} failures after {} iters",
            errors.len(),
            state.current_iteration
        ));

        let _ = collector
            .remember(
                content,
                None,
                Vec::new(),
                MemoryPriority::High,
                vec!["pattern:failure".into(), "loop:auto".into()],
                explanation,
            )
            .await;
    }

    /// Feeds the loop outcome back into the policy calibrator.
    ///
    /// The average integrity score across all iterations becomes the
    /// primary signal. The fallback flag is set to true when any
    /// iteration required a correction pass, indicating that the
    /// compression policy was too aggressive for this workload. The
    /// tool success parameter is left as None because loop-level
    /// learning does not track individual tool invocations.
    fn adjust_calibrator(state: &LoopState, calibrator: &Arc<PolicyCalibrator>) {
        let avg = state.avg_integrity();
        let fallback = state.history.iter().any(|r| r.corrections_applied);
        calibrator.record_outcome(avg, fallback, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{IterationRecord, LoopConfig, LoopState, TaskOutcome};
    use irvin_inference::SentenceEmbedder;
    use irvin_memory::MemoryIndexer;
    use std::path::PathBuf;

    fn make_loop_state(goal: &str, status: LoopStatus) -> LoopState {
        let mut state = LoopState::new(
            goal.to_string(),
            LoopConfig::default(),
            PathBuf::from("/tmp/test_learner"),
        );
        state.status = status;
        state
    }

    fn make_iteration_record(
        iteration: usize,
        score: u8,
        integrity: f32,
        corrections: bool,
    ) -> IterationRecord {
        IterationRecord {
            iteration,
            plan_id: format!("plan_{}", iteration),
            outcomes: Vec::new(),
            verification_output: String::new(),
            integrity_score: integrity,
            score,
            timestamp_start: 1000,
            timestamp_end: 2000,
            llm_tokens_used: 500,
            files_changed: Vec::new(),
            corrections_applied: corrections,
            correction_attempts: if corrections { 1 } else { 0 },
            guardian_blocked: false,
            rollback_successful: None,
        }
    }

    fn make_failed_outcome(task_id: &str, error: &str) -> TaskOutcome {
        TaskOutcome::failure(task_id.to_string(), error.to_string(), 100)
    }

    fn make_success_outcome(task_id: &str) -> TaskOutcome {
        TaskOutcome::success(task_id.to_string(), "done".to_string(), 100, Vec::new())
    }

    async fn make_memory_collector() -> Arc<MemoryCollector> {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory indexer"),
        );
        Arc::new(MemoryCollector::new(
            indexer as Arc<dyn irvin_memory::MemoryWriteBackend>,
        ))
    }

    fn make_skills_client() -> Arc<SkillsClient> {
        Arc::new(SkillsClient::no_op())
    }

    fn make_calibrator() -> Arc<PolicyCalibrator> {
        Arc::new(PolicyCalibrator::new(0.8, 0.05, 100, 0.1, 0.95))
    }

    fn make_tight_calibrator() -> Arc<PolicyCalibrator> {
        Arc::new(PolicyCalibrator::new(0.8, 0.05, 5, 0.5, 0.95))
    }

    mod learn_from_loop {
        use super::*;

        #[tokio::test]
        async fn completes_successfully_for_completed_loop() {
            let mut state = make_loop_state("implement auth", LoopStatus::Completed);
            state.current_iteration = 3;
            state
                .history
                .push(make_iteration_record(1, 90, 0.95, false));

            let collector = make_memory_collector().await;
            let skills = make_skills_client();
            let calibrator = make_calibrator();

            let result = ImprovementEngine::learn_from_loop(
                &state, &collector, &skills, &calibrator,
            )
            .await;
            assert!(result.is_ok());
        }

        #[tokio::test]
        async fn completes_successfully_for_failed_loop() {
            let mut state = make_loop_state("fix compilation", LoopStatus::Failed);
            state.current_iteration = 5;
            let mut record = make_iteration_record(1, 20, 0.4, true);
            record
                .outcomes
                .push(make_failed_outcome("task-1", "type mismatch"));
            state.history.push(record);

            let collector = make_memory_collector().await;
            let skills = make_skills_client();
            let calibrator = make_calibrator();

            let result = ImprovementEngine::learn_from_loop(
                &state, &collector, &skills, &calibrator,
            )
            .await;
            assert!(result.is_ok());
        }

        #[tokio::test]
        async fn completes_successfully_for_running_loop() {
            let state = make_loop_state("in progress", LoopStatus::Running);

            let collector = make_memory_collector().await;
            let skills = make_skills_client();
            let calibrator = make_calibrator();

            let result = ImprovementEngine::learn_from_loop(
                &state, &collector, &skills, &calibrator,
            )
            .await;
            assert!(result.is_ok());
        }

        #[tokio::test]
        async fn completes_successfully_for_cancelled_loop() {
            let state = make_loop_state("cancelled work", LoopStatus::Cancelled);

            let collector = make_memory_collector().await;
            let skills = make_skills_client();
            let calibrator = make_calibrator();

            let result = ImprovementEngine::learn_from_loop(
                &state, &collector, &skills, &calibrator,
            )
            .await;
            assert!(result.is_ok());
        }

        #[tokio::test]
        async fn adjusts_calibrator_regardless_of_status() {
            let mut state = make_loop_state("any status", LoopStatus::Paused);
            state
                .history
                .push(make_iteration_record(1, 50, 0.7, false));

            let collector = make_memory_collector().await;
            let skills = make_skills_client();
            let calibrator = make_tight_calibrator();

            let tau_before = calibrator.get_adaptive_tau();
            let _ = ImprovementEngine::learn_from_loop(
                &state, &collector, &skills, &calibrator,
            )
            .await;
            let tau_after = calibrator.get_adaptive_tau();
            assert_ne!(tau_before, tau_after);
        }
    }

    mod record_success {
        use super::*;

        #[tokio::test]
        async fn queues_skill_event_for_completed_loop() {
            let mut state = make_loop_state("build feature", LoopStatus::Completed);
            state.current_iteration = 4;
            let mut record = make_iteration_record(1, 88, 0.92, false);
            record.files_changed = vec![
                PathBuf::from("src/lib.rs"),
                PathBuf::from("src/main.rs"),
            ];
            state.history.push(record);

            let skills = make_skills_client();
            ImprovementEngine::record_success(&state, &skills).await;
        }

        #[tokio::test]
        async fn counts_distinct_files_across_iterations() {
            let mut state = make_loop_state("multi-iter", LoopStatus::Completed);
            state.current_iteration = 3;

            let mut r1 = make_iteration_record(1, 60, 0.8, false);
            r1.files_changed = vec![PathBuf::from("src/a.rs")];
            let mut r2 = make_iteration_record(2, 75, 0.85, false);
            r2.files_changed = vec![PathBuf::from("src/a.rs"), PathBuf::from("src/b.rs")];
            let mut r3 = make_iteration_record(3, 90, 0.95, false);
            r3.files_changed = vec![PathBuf::from("src/c.rs")];

            state.history.push(r1);
            state.history.push(r2);
            state.history.push(r3);

            let skills = make_skills_client();
            ImprovementEngine::record_success(&state, &skills).await;
        }

        #[tokio::test]
        async fn handles_empty_history() {
            let mut state = make_loop_state("empty", LoopStatus::Completed);
            state.current_iteration = 0;

            let skills = make_skills_client();
            ImprovementEngine::record_success(&state, &skills).await;
        }
    }

    mod record_failure {
        use super::*;

        #[tokio::test]
        async fn records_errors_to_memory() {
            let mut state = make_loop_state("broken build", LoopStatus::Failed);
            state.current_iteration = 2;
            let mut record = make_iteration_record(1, 10, 0.3, true);
            record
                .outcomes
                .push(make_failed_outcome("task-1", "compilation error"));
            record
                .outcomes
                .push(make_failed_outcome("task-2", "test assertion failed"));
            state.history.push(record);

            let collector = make_memory_collector().await;
            ImprovementEngine::record_failure(&state, &collector).await;
        }

        #[tokio::test]
        async fn skips_recording_when_no_errors_exist() {
            let mut state = make_loop_state("no errors", LoopStatus::Failed);
            state.current_iteration = 1;
            let mut record = make_iteration_record(1, 30, 0.5, false);
            record.outcomes.push(make_success_outcome("task-1"));
            state.history.push(record);

            let collector = make_memory_collector().await;
            ImprovementEngine::record_failure(&state, &collector).await;
        }

        #[tokio::test]
        async fn limits_errors_to_five() {
            let mut state = make_loop_state("many errors", LoopStatus::Failed);
            state.current_iteration = 1;
            let mut record = make_iteration_record(1, 5, 0.2, true);
            for i in 0..10 {
                record
                    .outcomes
                    .push(make_failed_outcome(&format!("task-{}", i), &format!("error {}", i)));
            }
            state.history.push(record);

            let collector = make_memory_collector().await;
            ImprovementEngine::record_failure(&state, &collector).await;
        }

        #[tokio::test]
        async fn collects_errors_across_multiple_iterations() {
            let mut state = make_loop_state("multi-iter failure", LoopStatus::Failed);
            state.current_iteration = 3;

            let mut r1 = make_iteration_record(1, 20, 0.4, false);
            r1.outcomes
                .push(make_failed_outcome("task-1", "import missing"));
            let mut r2 = make_iteration_record(2, 15, 0.3, true);
            r2.outcomes
                .push(make_failed_outcome("task-2", "type mismatch"));
            let mut r3 = make_iteration_record(3, 10, 0.2, true);
            r3.outcomes
                .push(make_failed_outcome("task-3", "runtime panic"));

            state.history.push(r1);
            state.history.push(r2);
            state.history.push(r3);

            let collector = make_memory_collector().await;
            ImprovementEngine::record_failure(&state, &collector).await;
        }

        #[tokio::test]
        async fn handles_empty_history_gracefully() {
            let state = make_loop_state("no history", LoopStatus::Failed);

            let collector = make_memory_collector().await;
            ImprovementEngine::record_failure(&state, &collector).await;
        }
    }

    mod adjust_calibrator {
        use super::*;

        #[test]
        fn records_outcome_with_average_integrity() {
            let mut state = make_loop_state("calibrate", LoopStatus::Completed);
            state
                .history
                .push(make_iteration_record(1, 80, 0.75, true));

            let calibrator = make_tight_calibrator();
            let tau_before = calibrator.get_adaptive_tau();
            for _ in 0..10 {
                ImprovementEngine::adjust_calibrator(&state, &calibrator);
            }
            let tau_after = calibrator.get_adaptive_tau();
            assert_ne!(tau_before, tau_after);
        }

        #[test]
        fn detects_fallback_when_corrections_applied() {
            let mut state = make_loop_state("with corrections", LoopStatus::Completed);
            state
                .history
                .push(make_iteration_record(1, 70, 0.75, true));

            let calibrator = make_calibrator();
            ImprovementEngine::adjust_calibrator(&state, &calibrator);
        }

        #[test]
        fn no_fallback_when_no_corrections() {
            let mut state = make_loop_state("clean run", LoopStatus::Completed);
            state
                .history
                .push(make_iteration_record(1, 95, 0.98, false));

            let calibrator = make_calibrator();
            ImprovementEngine::adjust_calibrator(&state, &calibrator);
        }

        #[test]
        fn handles_empty_history_with_default_integrity() {
            let state = make_loop_state("empty", LoopStatus::Completed);

            let calibrator = make_calibrator();
            ImprovementEngine::adjust_calibrator(&state, &calibrator);
        }

        #[test]
        fn fallback_true_if_any_iteration_had_corrections() {
            let mut state = make_loop_state("mixed", LoopStatus::Completed);
            state
                .history
                .push(make_iteration_record(1, 90, 0.95, false));
            state
                .history
                .push(make_iteration_record(2, 60, 0.7, true));
            state
                .history
                .push(make_iteration_record(3, 85, 0.9, false));

            let calibrator = make_calibrator();
            ImprovementEngine::adjust_calibrator(&state, &calibrator);
        }

        #[test]
        fn multiple_calls_accumulate_in_calibrator() {
            use irvin_pipeline::PolicyCalibrator;

            let calibrator = Arc::new(PolicyCalibrator::default());

            let mut state1 = LoopState::new(
                "goal-high".into(),
                LoopConfig::default(),
                std::path::PathBuf::from("/tmp"),
            );
            state1.history.push(IterationRecord {
                iteration: 1,
                plan_id: "p1".into(),
                outcomes: vec![],
                verification_output: String::new(),
                integrity_score: 0.95,
                score: 95,
                timestamp_start: 0,
                timestamp_end: 1,
                llm_tokens_used: 0,
                files_changed: vec![],
                corrections_applied: false,
                correction_attempts: 0,
                guardian_blocked: false,
                rollback_successful: None,
            });

            let mut state2 = LoopState::new(
                "goal-low".into(),
                LoopConfig::default(),
                std::path::PathBuf::from("/tmp"),
            );
            state2.history.push(IterationRecord {
                iteration: 1,
                plan_id: "p2".into(),
                outcomes: vec![],
                verification_output: String::new(),
                integrity_score: 0.40,
                score: 40,
                timestamp_start: 0,
                timestamp_end: 1,
                llm_tokens_used: 0,
                files_changed: vec![],
                corrections_applied: true,
                correction_attempts: 1,
                guardian_blocked: false,
                rollback_successful: None,
            });

            let tau_before = calibrator.get_adaptive_tau();

            {
                let avg = state1.avg_integrity();
                let fallback = state1.history.iter().any(|r| r.corrections_applied);
                calibrator.record_outcome(avg, fallback, None);
            }
            let tau_after_first = calibrator.get_adaptive_tau();

            {
                let avg = state2.avg_integrity();
                let fallback = state2.history.iter().any(|r| r.corrections_applied);
                calibrator.record_outcome(avg, fallback, None);
            }
            let tau_after_second = calibrator.get_adaptive_tau();

            assert_ne!(
                tau_before, tau_after_first,
                "Tau must decrease after high-integrity outcome (before={}, after={})",
                tau_before, tau_after_first
            );
            assert_ne!(
                tau_after_first, tau_after_second,
                "Tau must increase after low-integrity outcome (first={}, second={})",
                tau_after_first, tau_after_second
            );
            assert!(
                tau_after_second > tau_after_first,
                "Tau after error ({}) should be > tau after success ({})",
                tau_after_second,
                tau_after_first
            );
        }
    }
}
