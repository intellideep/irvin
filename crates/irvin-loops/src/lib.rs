//! Autonomous loop engine for iterative, self-correcting task execution.
//!
//! This crate implements the core orchestration layer that drives autonomous
//! software development loops. Each loop follows a generate-execute-evaluate-
//! correct cycle: a plan is generated from the goal, tasks are executed
//! against the workspace, the results are scored against quality thresholds,
//! and when the score falls below the configured threshold an automatic
//! correction pass attempts to repair the failures before the next iteration
//! begins.
//!
//! The crate is headless and API-driven by design. All interaction happens
//! through the public types re-exported here; no interactive prompts or
//! filesystem assumptions are made beyond the workspace path supplied by
//! the caller. Higher-level surfaces such as the Python SDK and the MCP
//! server build on top of this crate without modification.
//!
//! The main entry point is LoopOrchestrator, which owns the full lifecycle
//! of a loop from creation through completion or cancellation. The
//! orchestrator coordinates the other subsystems exposed here: TaskGenerator
//! produces plans, LoopTaskExecutor runs them, ResultEvaluator scores the
//! outcome, CorrectionEngine repairs failures, and ImprovementEngine
//! records what was learned for future iterations. LoopStore provides
//! durable persistence so that loops survive process restarts.

pub mod corrective;
pub mod evaluator;
pub mod executor;
pub mod generator;
pub mod learner;
pub mod orchestrator;
pub mod persistence;
pub mod types;

pub use corrective::CorrectionEngine;
pub use evaluator::ResultEvaluator;
pub use executor::LoopTaskExecutor;
pub use generator::TaskGenerator;
pub use learner::ImprovementEngine;
pub use orchestrator::{LoopEvent, LoopOrchestrator};
pub use persistence::LoopStore;
pub use types::{
    CorrectionResult, GlobalLoopConfig, IterationEvaluation, IterationRecord, IterationSummary,
    LoopConfig, LoopState, TaskOutcome,
};

#[cfg(test)]
mod tests {
    use super::*;

    mod public_api_surface {
        use super::*;

        #[test]
        fn correction_engine_is_instantiable() {
            let engine = CorrectionEngine;
            let _ = format!("{:?}", engine);
        }

        #[test]
        fn result_evaluator_is_instantiable() {
            let evaluator = ResultEvaluator;
            let _ = format!("{:?}", evaluator);
        }

        #[test]
        fn task_generator_is_instantiable() {
            let generator = TaskGenerator;
            let _ = format!("{:?}", generator);
        }

        #[test]
        fn improvement_engine_is_instantiable() {
            let engine = ImprovementEngine;
            let _ = format!("{:?}", engine);
        }

        #[test]
        fn loop_config_default_is_valid() {
            let config = LoopConfig::default();
            assert!(config.validate().is_ok());
            assert!(config.max_iterations > 0);
            assert!(config.evaluation_threshold > 0);
            assert!(config.evaluation_threshold <= 100);
            assert!(config.timeout_seconds > 0);
        }

        #[test]
        fn global_loop_config_default_has_sane_values() {
            let global = GlobalLoopConfig::default();
            assert!(global.defaults.validate().is_ok());
            assert!(global.max_concurrent_loops > 0);
        }

        #[test]
        fn loop_state_can_be_created() {
            let config = LoopConfig::default();
            let state = LoopState::new(
                "Implement feature X".to_string(),
                config,
                std::path::PathBuf::from("/tmp/test"),
            );
            assert!(!state.id.is_empty());
            assert_eq!(state.goal, "Implement feature X");
            assert_eq!(state.status, types::LoopStatus::Idle);
            assert_eq!(state.current_iteration, 0);
            assert!(state.history.is_empty());
        }

        #[test]
        fn task_outcome_success_constructor() {
            let outcome = TaskOutcome::success(
                "task-1".to_string(),
                "completed successfully".to_string(),
                150,
                vec![std::path::PathBuf::from("src/main.rs")],
            );
            assert!(outcome.success);
            assert_eq!(outcome.task_id, "task-1");
            assert!(outcome.error.is_none());
            assert_eq!(outcome.duration_ms, 150);
            assert_eq!(outcome.files_changed.len(), 1);
        }

        #[test]
        fn task_outcome_failure_constructor() {
            let outcome = TaskOutcome::failure(
                "task-2".to_string(),
                "compilation error".to_string(),
                200,
            );
            assert!(!outcome.success);
            assert_eq!(outcome.task_id, "task-2");
            assert!(outcome.output.is_none());
            assert_eq!(outcome.duration_ms, 200);
            assert!(outcome.files_changed.is_empty());
        }

        #[test]
        fn iteration_record_tracks_timing() {
            let record = IterationRecord {
                iteration: 1,
                plan_id: "plan-123".to_string(),
                outcomes: vec![],
                verification_output: "passed".to_string(),
                integrity_score: 0.92,
                score: 88,
                timestamp_start: 1000,
                timestamp_end: 1060,
                llm_tokens_used: 500,
                files_changed: vec![],
                corrections_applied: false,
                correction_attempts: 0,
                guardian_blocked: false,
                rollback_successful: None,
            };
            assert_eq!(record.duration_secs(), 60.0);
            assert_eq!(record.successful_tasks(), 0);
            assert_eq!(record.failed_tasks(), 0);
        }

        #[test]
        fn iteration_evaluation_threshold_check() {
            let eval = IterationEvaluation {
                score: 90,
                verification_passed: true,
                integrity_score: 0.95,
                files_modified: vec![],
                coverage_score: 80,
                diff_consistency: true,
                summary: "all good".to_string(),
                recommendations: vec![],
            };
            assert!(eval.is_successful(85));
            assert!(!eval.is_successful(95));
        }

        #[test]
        fn correction_result_fields_are_accessible() {
            let result = CorrectionResult {
                applied: true,
                attempts: 2,
                new_outcomes: vec![],
                new_evaluation: None,
                message: "Fixed".to_string(),
            };
            assert!(result.applied);
            assert_eq!(result.attempts, 2);
            assert!(result.new_outcomes.is_empty());
            assert!(result.new_evaluation.is_none());
        }

        #[test]
        fn loop_status_display_includes_icon() {
            use types::LoopStatus;
            let display = format!("{}", LoopStatus::Running);
            assert!(display.contains("Running"));
            let display = format!("{}", LoopStatus::Completed);
            assert!(display.contains("Completed"));
            let display = format!("{}", LoopStatus::Failed);
            assert!(display.contains("Failed"));
        }

        #[test]
        fn loop_status_terminal_detection() {
            use types::LoopStatus;
            assert!(!LoopStatus::Idle.is_terminal());
            assert!(!LoopStatus::Running.is_terminal());
            assert!(!LoopStatus::Paused.is_terminal());
            assert!(LoopStatus::Completed.is_terminal());
            assert!(LoopStatus::Failed.is_terminal());
            assert!(LoopStatus::Cancelled.is_terminal());
        }

        #[test]
        fn loop_status_can_iterate_only_when_running() {
            use types::LoopStatus;
            assert!(LoopStatus::Running.can_iterate());
            assert!(!LoopStatus::Idle.can_iterate());
            assert!(!LoopStatus::Paused.can_iterate());
            assert!(!LoopStatus::Completed.can_iterate());
            assert!(!LoopStatus::Failed.can_iterate());
            assert!(!LoopStatus::Cancelled.can_iterate());
        }

        #[test]
        fn loop_state_progress_calculation() {
            let config = LoopConfig::default();
            let mut state = LoopState::new(
                "test".to_string(),
                config,
                std::path::PathBuf::from("/tmp"),
            );
            assert_eq!(state.progress(), 0.0);
            state.current_iteration = state.max_iterations / 2;
            assert!((state.progress() - 0.5).abs() < 0.01);
            state.current_iteration = state.max_iterations;
            assert!((state.progress() - 1.0).abs() < 0.01);
        }

        #[test]
        fn loop_state_best_score_tracks_history() {
            let config = LoopConfig::default();
            let mut state = LoopState::new(
                "test".to_string(),
                config,
                std::path::PathBuf::from("/tmp"),
            );
            assert_eq!(state.best_score(), 0);
            state.history.push(IterationRecord {
                iteration: 1,
                plan_id: "p1".to_string(),
                outcomes: vec![],
                verification_output: String::new(),
                integrity_score: 0.8,
                score: 70,
                timestamp_start: 0,
                timestamp_end: 10,
                llm_tokens_used: 0,
                files_changed: vec![],
                corrections_applied: false,
                correction_attempts: 0,
                guardian_blocked: false,
                rollback_successful: None,
            });
            assert_eq!(state.best_score(), 70);
            state.history.push(IterationRecord {
                iteration: 2,
                plan_id: "p2".to_string(),
                outcomes: vec![],
                verification_output: String::new(),
                integrity_score: 0.9,
                score: 85,
                timestamp_start: 10,
                timestamp_end: 20,
                llm_tokens_used: 0,
                files_changed: vec![],
                corrections_applied: false,
                correction_attempts: 0,
                guardian_blocked: false,
                rollback_successful: None,
            });
            assert_eq!(state.best_score(), 85);
        }

        #[test]
        fn loop_state_avg_integrity() {
            let config = LoopConfig::default();
            let mut state = LoopState::new(
                "test".to_string(),
                config,
                std::path::PathBuf::from("/tmp"),
            );
            assert!((state.avg_integrity() - 1.0).abs() < f32::EPSILON);
            state.history.push(IterationRecord {
                iteration: 1,
                plan_id: "p1".to_string(),
                outcomes: vec![],
                verification_output: String::new(),
                integrity_score: 0.8,
                score: 70,
                timestamp_start: 0,
                timestamp_end: 10,
                llm_tokens_used: 0,
                files_changed: vec![],
                corrections_applied: false,
                correction_attempts: 0,
                guardian_blocked: false,
                rollback_successful: None,
            });
            state.history.push(IterationRecord {
                iteration: 2,
                plan_id: "p2".to_string(),
                outcomes: vec![],
                verification_output: String::new(),
                integrity_score: 0.9,
                score: 80,
                timestamp_start: 10,
                timestamp_end: 20,
                llm_tokens_used: 0,
                files_changed: vec![],
                corrections_applied: false,
                correction_attempts: 0,
                guardian_blocked: false,
                rollback_successful: None,
            });
            let avg = state.avg_integrity();
            assert!((avg - 0.85).abs() < 0.01);
        }

        #[test]
        fn loop_state_budget_exhaustion() {
            let mut config = LoopConfig::default();
            config.max_llm_tokens_per_loop = Some(1000);
            let mut state = LoopState::new(
                "test".to_string(),
                config,
                std::path::PathBuf::from("/tmp"),
            );
            assert!(!state.budget_exhausted());
            state.total_tokens_used = 500;
            assert!(!state.budget_exhausted());
            state.total_tokens_used = 1000;
            assert!(state.budget_exhausted());
            state.total_tokens_used = 1500;
            assert!(state.budget_exhausted());
        }

        #[test]
        fn loop_state_iterations_exhausted() {
            let config = LoopConfig::default();
            let mut state = LoopState::new(
                "test".to_string(),
                config,
                std::path::PathBuf::from("/tmp"),
            );
            assert!(!state.iterations_exhausted());
            state.current_iteration = state.max_iterations;
            assert!(state.iterations_exhausted());
            state.current_iteration = state.max_iterations + 1;
            assert!(state.iterations_exhausted());
        }

        #[test]
        fn loop_config_rejects_zero_iterations() {
            let mut config = LoopConfig::default();
            config.max_iterations = 0;
            assert!(config.validate().is_err());
        }

        #[test]
        fn loop_config_rejects_threshold_above_100() {
            let mut config = LoopConfig::default();
            config.evaluation_threshold = 101;
            assert!(config.validate().is_err());
        }

        #[test]
        fn loop_config_rejects_excessive_correction_attempts() {
            let mut config = LoopConfig::default();
            config.max_correction_attempts = 11;
            assert!(config.validate().is_err());
        }

        #[test]
        fn correction_engine_build_correction_plan() {
            let errors = vec![
                "compilation error in main".to_string(),
                "test failure in auth".to_string(),
                "import missing for serde".to_string(),
            ];
            let plan = CorrectionEngine::build_correction_plan(&errors);
            assert!(plan.total_tasks >= 2);
        }

        #[test]
        fn correction_engine_deduplicates_error_classes() {
            let errors = vec![
                "compilation error one".to_string(),
                "compilation error two".to_string(),
                "compilation error three".to_string(),
            ];
            let plan = CorrectionEngine::build_correction_plan(&errors);
            let fix_tasks: Vec<_> = plan
                .tasks
                .values()
                .filter(|t| matches!(t.kind, irvin_planner::types::TaskKind::Fix { .. }))
                .collect();
            assert_eq!(fix_tasks.len(), 1);
        }

        #[test]
        fn correction_engine_plan_always_has_verify() {
            let errors = vec!["some error".to_string()];
            let plan = CorrectionEngine::build_correction_plan(&errors);
            let has_verify = plan
                .tasks
                .values()
                .any(|t| matches!(t.kind, irvin_planner::types::TaskKind::Verify { .. }));
            assert!(has_verify);
        }

        #[test]
        fn correction_engine_handles_empty_errors() {
            let errors: Vec<String> = vec![];
            let plan = CorrectionEngine::build_correction_plan(&errors);
            assert!(plan.total_tasks >= 1);
            let has_verify = plan
                .tasks
                .values()
                .any(|t| matches!(t.kind, irvin_planner::types::TaskKind::Verify { .. }));
            assert!(has_verify);
        }

        #[test]
        fn loop_state_touch_updates_timestamp() {
            let config = LoopConfig::default();
            let mut state = LoopState::new(
                "test".to_string(),
                config,
                std::path::PathBuf::from("/tmp"),
            );
            let before = state.updated_at;
            std::thread::sleep(std::time::Duration::from_millis(1100));
            state.touch();
            assert!(state.updated_at > before);
        }

        #[test]
        fn loop_state_with_agent_preserves_agent_id() {
            let config = LoopConfig::default();
            let state = LoopState::new_with_agent(
                "test".to_string(),
                config,
                std::path::PathBuf::from("/tmp"),
                "agent-alpha".to_string(),
            );
            assert_eq!(state.agent_id, Some("agent-alpha".to_string()));
        }
    }
}
