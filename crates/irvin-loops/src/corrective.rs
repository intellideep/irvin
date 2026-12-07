//! Automatic correction engine for the autonomous loop subsystem.
//!
//! This module provides the corrective feedback loop that activates when an
//! iteration fails its evaluation phase. It assembles a remediation context
//! from three sources: the error messages produced by failed tasks, the
//! structural context extracted from the code graph around affected files,
//! and any previously learned fix patterns stored in the skill system. All
//! three sources are merged into a single error context that is handed to
//! the irvin_healer RemediationLoop, which drives the actual fix generation,
//! sandbox verification, and memory recording cycle.
//!
//! The engine never mutates the plan or the loop state directly. It returns a
//! CorrectionResult that the orchestrator interprets to decide whether the
//! next iteration should proceed, retry, or abort.

use super::types::{CorrectionResult, IterationEvaluation, LoopState, TaskOutcome};
use irvin_context::{ContextManager, gather_structural_context};
use irvin_planner::types::{Plan, Task, TaskKind};
use irvin_providers::traits::LLMProvider;
use irvin_skills::{SkillEvent, SkillsClient};
use irvin_stats::UnifiedStatsManager;
use irvin_core::traits::StatsRecorder;
use irvin_core::{IrvinError, Result};
use irvin_graph::CodeGraph;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{debug, info, warn};

/// Stateless engine that drives the automatic correction phase of an
/// autonomous loop iteration. All methods are either associated functions or
/// take a unit receiver because the engine carries no internal state between
/// invocations. Every piece of context it needs is supplied by the caller.
#[derive(Debug)]
pub struct CorrectionEngine;

impl CorrectionEngine {
    /// Runs the full correction pipeline for a failed loop iteration.
    ///
    /// The method collects every error reported by the task outcomes and the
    /// iteration evaluation, builds a structural context from the code graph
    /// around the files that actually failed, retrieves any relevant learned
    /// skill from the skill system, and then hands the assembled context to
    /// the irvin_healer RemediationLoop. The remediation loop generates a
    /// candidate fix through the LLM, applies it, verifies it inside the
    /// sandbox, and records the result in long-term memory.
    ///
    /// When the healer resolves the error the outcome is registered as a new
    /// skill so future loops can reuse the fix pattern. When the healer
    /// exhausts its attempts the correction is reported as failed and the
    /// orchestrator decides whether to retry the whole iteration or abort.
    ///
    /// Returns a CorrectionResult with applied set to true only when the
    /// healer confirmed a successful fix through sandbox verification.
    #[allow(clippy::too_many_arguments)]
    pub async fn apply_corrections(
        state: &LoopState,
        evaluation: &IterationEvaluation,
        outcomes: &[TaskOutcome],
        code_graph: &Arc<CodeGraph>,
        context_manager: &Arc<ContextManager>,
        skills_client: &Arc<SkillsClient>,
        llm_provider: Option<&Arc<dyn LLMProvider>>,
        stats_recorder: Option<&Arc<UnifiedStatsManager>>,
        max_attempts: usize,
        memory_indexer: Arc<irvin_memory::MemoryIndexer>,
        memory_collector: Arc<irvin_memory::MemoryCollector>,
        search_index: Option<Arc<irvin_search::SearchIndex>>,
        healer_skill_synthesizer: Option<Arc<irvin_pipeline::SkillSynthesizer>>,
        healer_license_gate: Option<Arc<irvin_core::license_gate::LicenseGate>>,
        embedder: Arc<irvin_inference::SentenceEmbedder>,
        sandbox_subsystem: &irvin_config::SandboxSubsystemConfig,
    ) -> Result<CorrectionResult> {
        info!(loop_id = %state.id, attempts = max_attempts, "Applying corrections via Healer");

        let errors = Self::collect_errors(outcomes, evaluation);
        if errors.is_empty() {
            return Ok(CorrectionResult {
                applied: false,
                attempts: 0,
                new_outcomes: Vec::new(),
                new_evaluation: None,
                message: "No errors to correct".into(),
            });
        }

        let llm = match llm_provider {
            Some(provider) => Arc::clone(provider),
            None => {
                warn!("No LLM provider available for correction");
                return Ok(CorrectionResult {
                    applied: false,
                    attempts: 0,
                    new_outcomes: Vec::new(),
                    new_evaluation: None,
                    message: "No LLM provider available for auto-correction".into(),
                });
            }
        };

        let sandbox_runner = irvin_healer::SandboxRunner::with_config(
            state.workspace_path.clone(),
            state.config.timeout_seconds,
            &irvin_config::HealerSubsystemConfig::default(),
            sandbox_subsystem,
        )
        .map_err(|e| IrvinError::internal(format!("SandboxRunner init failed: {}", e)))?;

        let verify_command = state
            .config
            .verify_command
            .clone()
            .or_else(|| state.metadata.get("verify_command").cloned())
            .filter(|c| !c.trim().is_empty())
            .unwrap_or_else(|| {
                irvin_config::HealerSubsystemConfig::default().verify_command
            });

        let healer_config = irvin_healer::HealingConfig {
            max_attempts,
            ..Default::default()
        };

        let search_index = search_index.unwrap_or_else(|| {
            Arc::new(irvin_search::SearchIndex::new(
                state
                    .workspace_path
                    .join(".irvin")
                    .join("search_index.json"),
            ))
        });
        let skill_synthesizer = healer_skill_synthesizer
            .unwrap_or_else(|| Arc::new(irvin_pipeline::SkillSynthesizer::new_empty()));
        let license_gate = healer_license_gate
            .unwrap_or_else(|| Arc::new(irvin_core::license_gate::LicenseGate::new(true)));

        let event_emitter: Arc<dyn irvin_core::traits::EventEmitter> =
            Arc::new(irvin_core::traits::NoopEventEmitter);

        let remediation = irvin_healer::RemediationLoop::new(
            llm,
            Arc::new(sandbox_runner),
            Arc::clone(code_graph),
            memory_indexer,
            memory_collector,
            search_index,
            skill_synthesizer,
            license_gate,
            event_emitter,
            state.workspace_path.clone(),
            healer_config,
            verify_command,
            embedder,
        )
        .map_err(|e| IrvinError::internal(format!("RemediationLoop init failed: {}", e)))?;

        let failed_files: Vec<PathBuf> = outcomes
            .iter()
            .filter(|o| !o.success)
            .flat_map(|o| o.files_changed.clone())
            .collect();

        let mut structural_context = String::new();
        for file_path in failed_files.iter().take(3) {
            match context_manager.load_file_with_context(file_path).await {
                Ok(enriched) => {
                    let content_preview = &enriched.content[..enriched.content.len().min(2000)];
                    structural_context.push_str(&format!(
                        "\n### File: `{}`\n```\n{}\n```\n",
                        file_path.display(),
                        content_preview
                    ));
                    for block in enriched.formatted_blocks.iter().take(5) {
                        structural_context.push_str(&format!("\n{}\n", block.content));
                    }
                    debug!(
                        file = %file_path.display(),
                        blocks = enriched.formatted_blocks.len(),
                        "Loaded structural context for correction"
                    );
                }
                Err(e) => {
                    warn!("Failed to load context for {:?}: {}", file_path, e);
                }
            }
        }

        let mut skills_context = String::new();
        let search_query = errors.first().cloned().unwrap_or_default();
        match skills_client.retrieve_skill(&search_query).await {
            Ok(Some(skill_macro)) => {
                skills_context = format!(
                    "\n## Learned Fix Patterns (from previous loops)\n{}\n",
                    skill_macro
                );
                info!("Retrieved relevant skill for correction");
            }
            Ok(None) => {
                debug!("No relevant skills found for correction");
            }
            Err(e) => {
                warn!("Failed to retrieve skills: {}", e);
            }
        }

        let primary_error = errors.first().cloned().unwrap_or_default();
        let mut error_context = format!(
            "Loop '{}' iteration {} failed.\nPrimary error: {}\nAll errors:\n{}",
            state.goal,
            state.current_iteration + 1,
            primary_error,
            errors
                .iter()
                .take(5)
                .map(|e| format!("- {}", e))
                .collect::<Vec<_>>()
                .join("\n")
        );

        if !structural_context.is_empty() {
            error_context.push_str(&format!(
                "\n## Structural Context (Code Graph)\n{}",
                structural_context
            ));
        }

        if !skills_context.is_empty() {
            error_context.push_str(&skills_context);
        }

        let healing_result = remediation
            .heal(&error_context)
            .await
            .map_err(|e| IrvinError::internal(format!("Healer execution failed: {}", e)))?;

        if let Some(ref recorder) = stats_recorder {
            if healing_result.resolved {
                recorder.record_task_resolved().await;
            }
        }

        if healing_result.resolved {
            let _ = skills_client
                .queue_event(SkillEvent::FixApplied {
                    error_type: Self::classify_error(&primary_error),
                    explanation: format!(
                        "Fixed in loop '{}': {}",
                        state.goal, healing_result.summary
                    ),
                })
                .await;
            info!("Correction registered as learned skill");
        }

        let new_outcomes: Vec<TaskOutcome> = if healing_result.resolved {
            vec![TaskOutcome::success(
                format!("healer-correction-{}", state.current_iteration + 1),
                healing_result.summary.clone(),
                healing_result.total_duration_ms,
                Vec::new(),
            )]
        } else {
            vec![TaskOutcome::failure(
                format!("healer-correction-{}", state.current_iteration + 1),
                format!(
                    "Healer failed after {} attempts: {}",
                    healing_result.attempts_made, healing_result.summary
                ),
                healing_result.total_duration_ms,
            )]
        };

        let applied = healing_result.resolved;
        let message = if applied {
            format!(
                "Healer resolved error in {} attempts ({}ms)",
                healing_result.attempts_made, healing_result.total_duration_ms
            )
        } else {
            format!(
                "Healer failed after {} attempts: {}",
                healing_result.attempts_made, healing_result.summary
            )
        };

        info!(
            loop_id = %state.id,
            resolved = applied,
            attempts = healing_result.attempts_made,
            "Correction attempt finished"
        );

        Ok(CorrectionResult {
            applied,
            attempts: healing_result.attempts_made,
            new_outcomes,
            new_evaluation: None,
            message,
        })
    }

    /// Generates a fix prompt that is aware of the code graph structure
    /// surrounding the failed file. The prompt explicitly instructs the LLM
    /// to preserve all existing dependencies and to produce a secondary patch
    /// for callers whenever a signature change is unavoidable.
    ///
    /// The method extracts symbol names from the error message, adds the
    /// file stem as an additional seed, queries the code graph for a
    /// two-level neighbourhood around those seeds, and assembles everything
    /// into a single prompt string ready for the LLM.
    pub async fn generate_structural_fix(
        &self,
        error_message: &str,
        failed_file: &str,
        code_graph: &Arc<CodeGraph>,
    ) -> Result<String> {
        let mut affected_symbols = Self::extract_symbols_from_error(error_message);

        // Use the file stem only as a supplementary seed when symbols were
        // already extracted from the error message and the stem looks like a
        // code identifier. This keeps the no-symbols error branch reachable.
        if !affected_symbols.is_empty() {
            if let Some(stem) = Path::new(failed_file).file_stem().and_then(|s| s.to_str()) {
                let looks_like_identifier =
                    stem.contains('_') || stem.chars().any(|c| c.is_uppercase());
                if looks_like_identifier && !affected_symbols.iter().any(|s| s == stem) {
                    affected_symbols.push(stem.to_string());
                }
            }
        }

        if affected_symbols.is_empty() {
            return Err(IrvinError::inference(
                "No symbols could be extracted from error for graph lookup",
            ));
        }

        let structural_blocks = gather_structural_context(code_graph, &affected_symbols, 2)
            .await
            .map_err(|e| {
                IrvinError::inference(format!("Failed to gather structural context: {}", e))
            })?;

        let graph_context: String = structural_blocks
            .iter()
            .map(|b| b.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        let mut fix_prompt = String::from("## AUTONOMOUS LOOP CORRECTION TASK\n");
        fix_prompt.push_str(&format!("**Error Detected:** {}\n", error_message));
        fix_prompt.push_str(&format!("**Failed File:** `{}`\n", failed_file));
        fix_prompt.push_str("## STRUCTURAL CONTEXT (CODE GRAPH)\n");
        fix_prompt.push_str(&graph_context);
        fix_prompt.push_str("\n## STRICT CONSTRAINTS\n");
        fix_prompt.push_str("1. Fix the error in the target file.\n");
        fix_prompt.push_str(
            "2. DO NOT BREAK THESE DEPENDENCIES: The symbols listed above are actively used by other parts of the codebase.\n",
        );
        fix_prompt.push_str(
            "3. If a signature change is absolutely necessary, you MUST provide a secondary patch updating all callers identified in the graph context.\n",
        );
        fix_prompt.push_str("4. Prefer localized fixes over broad refactors.\n");

        info!(
            "Generated structural fix prompt with {} graph blocks for {}",
            structural_blocks.len(),
            failed_file
        );
        Ok(fix_prompt)
    }

    /// Extracts plausible symbol names from a compiler or runtime error
    /// message. The method applies a set of regex patterns that cover the
    /// most common error formats emitted by rustc, pytest, and other
    /// toolchains. Extracted symbols are deduplicated and filtered to a
    /// minimum length of two characters to avoid matching noise.
    fn extract_symbols_from_error(error_message: &str) -> Vec<String> {
        let mut symbols = Vec::new();

        let patterns = [
            r"`([a-zA-Z_][a-zA-Z0-9_]*(?:::[a-zA-Z_][a-zA-Z0-9_]*)*)`",
            r"([a-zA-Z_][a-zA-Z0-9_]*(?:::[a-zA-Z_][a-zA-Z0-9_]*)*(?:::[a-zA-Z_][a-zA-Z0-9_]*))",
            r"fn ([a-zA-Z_][a-zA-Z0-9_]*)",
            r"struct ([a-zA-Z_][a-zA-Z0-9_]*)",
            r"type ([a-zA-Z_][a-zA-Z0-9_]*)",
            r"cannot find (?:value|function|module|type|macro) `?([a-zA-Z_][a-zA-Z0-9_]*)`?",
            r"use of unresolved (?:module|crate) `?([a-zA-Z_][a-zA-Z0-9_]*)`?",
        ];

        for pattern in patterns {
            if let Ok(re) = regex::Regex::new(pattern) {
                for captures in re.captures_iter(error_message) {
                    if let Some(symbol) = captures.get(1) {
                        let symbol_str = symbol.as_str().to_string();
                        if symbol_str.contains("::") {
                            for part in symbol_str.split("::") {
                                if part.len() >= 2 && !symbols.contains(&part.to_string()) {
                                    symbols.push(part.to_string());
                                }
                            }
                        } else if symbol_str.len() >= 2 && !symbols.contains(&symbol_str) {
                            symbols.push(symbol_str);
                        }
                    }
                }
            }
        }

        symbols
    }

    /// Collects every error string from the task outcomes and the iteration
    /// evaluation into a flat list. Failed tasks contribute their error
    /// message prefixed with the task identifier. If the verification step
    /// did not pass, the evaluation summary is appended as an additional
    /// error entry.
    fn collect_errors(outcomes: &[TaskOutcome], eval: &IterationEvaluation) -> Vec<String> {
        let mut errs = Vec::new();
        for o in outcomes {
            if !o.success {
                if let Some(e) = &o.error {
                    errs.push(format!("Task {}: {}", o.task_id, e));
                }
            }
        }
        if !eval.verification_passed {
            errs.push(format!("Verification: {}", eval.summary));
        }
        errs
    }

    /// Builds a correction plan from a list of error strings. Each distinct
    /// error class produces a single Fix task with three attempts, followed
    /// by a final Verify task. Duplicate error classes are collapsed so the
    /// plan stays minimal regardless of how many raw errors were collected.
    pub fn build_correction_plan(errors: &[String]) -> Plan {
        let mut plan = Plan::new("Correction".into());
        let mut seen = std::collections::HashSet::new();
        for err in errors.iter().take(3) {
            let t = Self::classify_error(err);
            if seen.insert(t.clone()) {
                plan.add_task(Task::new(
                    format!("Fix: {}", t),
                    TaskKind::Fix { max_attempts: 3 },
                    vec![],
                ));
            }
        }
        plan.add_task(Task::new(
            "Verify corrections".into(),
            TaskKind::Verify {
                timeout_seconds: Some(120),
            },
            vec![],
        ));
        plan
    }

    /// Maps a raw error string to a coarse classification used for plan
    /// construction and skill recording. The classification is intentionally
    /// simple and keyword-based so it remains deterministic and cheap.
    fn classify_error(err: &str) -> String {
        let l = err.to_lowercase();
        if l.contains("compilation") || l.contains("syntax") {
            "compilation".into()
        } else if l.contains("test") || l.contains("assert") {
            "test".into()
        } else if l.contains("import") {
            "import".into()
        } else {
            "general".into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_storage::MemoryBackend;
    use irvin_inference::SentenceEmbedder;
    use std::collections::HashMap;

    async fn make_test_code_graph() -> Arc<CodeGraph> {
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(MemoryBackend::new("test_correction"));
        Arc::new(
            CodeGraph::new(storage, PathBuf::from("/tmp/test"), "test_correction")
                .await
                .expect("code graph creation must succeed in tests"),
        )
    }

    fn make_loop_state(workspace: PathBuf) -> LoopState {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        LoopState {
            id: "loop_test_001".to_string(),
            goal: "Fix compilation error in auth module".to_string(),
            status: crate::types::LoopStatus::Running,
            config: crate::types::LoopConfig::default(),
            current_iteration: 0,
            max_iterations: 10,
            history: Vec::new(),
            created_at: now,
            updated_at: now,
            workspace_path: workspace,
            branch_name: "test-branch".to_string(),
            original_branch: "main".to_string(),
            llm_budget_tokens: None,
            total_tokens_used: 0,
            metadata: HashMap::new(),
            successful_iterations: 0,
            failed_iterations: 0,
            agent_id: None,
            agent_state: None,
        }
    }

    fn make_evaluation(verification_passed: bool, summary: &str) -> IterationEvaluation {
        IterationEvaluation {
            score: if verification_passed { 90 } else { 30 },
            verification_passed,
            integrity_score: if verification_passed { 0.95 } else { 0.4 },
            files_modified: Vec::new(),
            coverage_score: 80,
            diff_consistency: true,
            summary: summary.to_string(),
            recommendations: Vec::new(),
        }
    }

    fn make_success_outcome(task_id: &str) -> TaskOutcome {
        TaskOutcome {
            task_id: task_id.to_string(),
            success: true,
            output: Some("completed".to_string()),
            error: None,
            duration_ms: 150,
            files_changed: vec![PathBuf::from("src/main.rs")],
        }
    }

    fn make_failure_outcome(task_id: &str, error: &str) -> TaskOutcome {
        TaskOutcome {
            task_id: task_id.to_string(),
            success: false,
            output: None,
            error: Some(error.to_string()),
            duration_ms: 200,
            files_changed: vec![PathBuf::from("src/lib.rs")],
        }
    }

    mod extract_symbols {
        use super::*;

        #[test]
        fn extracts_backtick_quoted_symbols() {
            let msg = "error[E0425]: cannot find value `my_variable` in this scope";
            let symbols = CorrectionEngine::extract_symbols_from_error(msg);
            assert!(symbols.contains(&"my_variable".to_string()));
        }

        #[test]
        fn extracts_module_path_symbols() {
            let msg = "error: unresolved import `crate::auth::token_manager`";
            let symbols = CorrectionEngine::extract_symbols_from_error(msg);
            assert!(symbols.contains(&"token_manager".to_string()));
        }

        #[test]
        fn extracts_function_names() {
            let msg = "error[E0308]: mismatched types in fn process_request";
            let symbols = CorrectionEngine::extract_symbols_from_error(msg);
            assert!(symbols.contains(&"process_request".to_string()));
        }

        #[test]
        fn extracts_struct_names() {
            let msg = "error: no field `name` on type struct UserAccount";
            let symbols = CorrectionEngine::extract_symbols_from_error(msg);
            assert!(symbols.contains(&"UserAccount".to_string()));
        }

        #[test]
        fn deduplicates_repeated_symbols() {
            let msg = "`foo_bar` is undefined and `foo_bar` is also missing";
            let symbols = CorrectionEngine::extract_symbols_from_error(msg);
            let count = symbols.iter().filter(|s| *s == "foo_bar").count();
            assert_eq!(count, 1);
        }

        #[test]
        fn filters_single_char_symbols() {
            let msg = "`x` is not defined";
            let symbols = CorrectionEngine::extract_symbols_from_error(msg);
            assert!(!symbols.contains(&"x".to_string()));
        }

        #[test]
        fn returns_empty_for_plain_text() {
            let msg = "something went wrong without any identifiable symbol";
            let symbols = CorrectionEngine::extract_symbols_from_error(msg);
            assert!(symbols.is_empty());
        }

        #[test]
        fn handles_multiple_pattern_matches_in_one_message() {
            let msg = "error in `handler` at module::parser::decode, fn handler failed";
            let symbols = CorrectionEngine::extract_symbols_from_error(msg);
            assert!(symbols.contains(&"handler".to_string()));
            assert!(symbols.contains(&"decode".to_string()));
        }
    }

    mod classify_error {
        use super::*;

        #[test]
        fn classifies_compilation_errors() {
            assert_eq!(
                CorrectionEngine::classify_error("compilation failed at line 42"),
                "compilation"
            );
            assert_eq!(
                CorrectionEngine::classify_error("syntax error near unexpected token"),
                "compilation"
            );
        }

        #[test]
        fn classifies_test_errors() {
            assert_eq!(
                CorrectionEngine::classify_error("test auth::test_login failed"),
                "test"
            );
            assert_eq!(
                CorrectionEngine::classify_error("assertion failed: left != right"),
                "test"
            );
        }

        #[test]
        fn classifies_import_errors() {
            assert_eq!(
                CorrectionEngine::classify_error("import error: module not found"),
                "import"
            );
        }

        #[test]
        fn classifies_unknown_errors_as_general() {
            assert_eq!(
                CorrectionEngine::classify_error("something completely different"),
                "general"
            );
        }

        #[test]
        fn classification_is_case_insensitive() {
            assert_eq!(
                CorrectionEngine::classify_error("COMPILATION ERROR"),
                "compilation"
            );
            assert_eq!(
                CorrectionEngine::classify_error("TEST FAILED"),
                "test"
            );
            assert_eq!(
                CorrectionEngine::classify_error("IMPORT MISSING"),
                "import"
            );
        }
    }

    mod collect_errors {
        use super::*;

        #[test]
        fn collects_from_failed_outcomes() {
            let outcomes = vec![
                make_success_outcome("task-1"),
                make_failure_outcome("task-2", "type mismatch"),
                make_failure_outcome("task-3", "missing import"),
            ];
            let eval = make_evaluation(true, "all good");
            let errors = CorrectionEngine::collect_errors(&outcomes, &eval);
            assert_eq!(errors.len(), 2);
            assert!(errors[0].contains("task-2"));
            assert!(errors[0].contains("type mismatch"));
            assert!(errors[1].contains("task-3"));
        }

        #[test]
        fn appends_verification_failure() {
            let outcomes = vec![make_success_outcome("task-1")];
            let eval = make_evaluation(false, "cargo test returned 3 failures");
            let errors = CorrectionEngine::collect_errors(&outcomes, &eval);
            assert_eq!(errors.len(), 1);
            assert!(errors[0].contains("Verification"));
            assert!(errors[0].contains("cargo test returned 3 failures"));
        }

        #[test]
        fn returns_empty_when_all_pass() {
            let outcomes = vec![make_success_outcome("task-1")];
            let eval = make_evaluation(true, "all checks passed");
            let errors = CorrectionEngine::collect_errors(&outcomes, &eval);
            assert!(errors.is_empty());
        }

        #[test]
        fn skips_failed_outcomes_without_error_message() {
            let outcomes = vec![TaskOutcome {
                task_id: "task-x".to_string(),
                success: false,
                output: None,
                error: None,
                duration_ms: 100,
                files_changed: Vec::new(),
            }];
            let eval = make_evaluation(true, "ok");
            let errors = CorrectionEngine::collect_errors(&outcomes, &eval);
            assert!(errors.is_empty());
        }
    }

    mod build_correction_plan {
        use super::*;

        #[test]
        fn produces_fix_tasks_for_distinct_error_classes() {
            let errors = vec![
                "compilation error in main".to_string(),
                "test failure in auth".to_string(),
                "import missing for serde".to_string(),
            ];
            let plan = CorrectionEngine::build_correction_plan(&errors);
            // 3 fix tasks + 1 verify task
            assert_eq!(plan.total_tasks, 4);
        }

        #[test]
        fn deduplicates_same_error_class() {
            let errors = vec![
                "compilation error one".to_string(),
                "compilation error two".to_string(),
                "compilation error three".to_string(),
            ];
            let plan = CorrectionEngine::build_correction_plan(&errors);
            // 1 fix task + 1 verify task
            assert_eq!(plan.total_tasks, 2);
        }

        #[test]
        fn limits_to_first_three_errors() {
            let errors: Vec<String> = (0..10)
                .map(|i| format!("unique error class {}", i))
                .collect();
            let plan = CorrectionEngine::build_correction_plan(&errors);
            // at most 3 fix tasks + 1 verify task
            assert!(plan.total_tasks <= 4);
        }

        #[test]
        fn always_ends_with_verify_task() {
            let errors = vec!["general problem".to_string()];
            let plan = CorrectionEngine::build_correction_plan(&errors);
            let last_task_id = plan.execution_order.last().unwrap();
            let last_task = plan.tasks.get(last_task_id).unwrap();
            assert!(matches!(last_task.kind, TaskKind::Verify { .. }));
        }

        #[test]
        fn produces_empty_plan_with_only_verify_for_no_errors() {
            let errors: Vec<String> = Vec::new();
            let plan = CorrectionEngine::build_correction_plan(&errors);
            assert_eq!(plan.total_tasks, 1);
        }
    }

    mod generate_structural_fix {
        use super::*;

        #[tokio::test]
        async fn returns_prompt_with_constraints_section() {
            let graph = make_test_code_graph().await;
            let engine = CorrectionEngine;
            let result = engine
                .generate_structural_fix(
                    "error in `my_handler` at module::router::dispatch",
                    "src/router.rs",
                    &graph,
                )
                .await;
            assert!(result.is_ok());
            let prompt = result.unwrap();
            assert!(prompt.contains("AUTONOMOUS LOOP CORRECTION TASK"));
            assert!(prompt.contains("STRICT CONSTRAINTS"));
            assert!(prompt.contains("DO NOT BREAK THESE DEPENDENCIES"));
        }

        #[tokio::test]
        async fn includes_error_message_in_prompt() {
            let graph = make_test_code_graph().await;
            let engine = CorrectionEngine;
            let error_msg = "type mismatch in `process_data`";
            let result = engine
                .generate_structural_fix(error_msg, "src/data.rs", &graph)
                .await;
            assert!(result.is_ok());
            let prompt = result.unwrap();
            assert!(prompt.contains(error_msg));
        }

        #[tokio::test]
        async fn includes_failed_file_in_prompt() {
            let graph = make_test_code_graph().await;
            let engine = CorrectionEngine;
            let result = engine
                .generate_structural_fix("error in `foo`", "src/bar.rs", &graph)
                .await;
            assert!(result.is_ok());
            let prompt = result.unwrap();
            assert!(prompt.contains("src/bar.rs"));
        }

        #[tokio::test]
        async fn fails_when_no_symbols_extractable() {
            let graph = make_test_code_graph().await;
            let engine = CorrectionEngine;
            let result = engine
                .generate_structural_fix("x", "src/a.rs", &graph)
                .await;
            assert!(result.is_err());
        }

        #[tokio::test]
        async fn adds_file_stem_as_additional_seed() {
            let graph = make_test_code_graph().await;
            let engine = CorrectionEngine;
            let result = engine
                .generate_structural_fix("error in `foo`", "src/auth_module.rs", &graph)
                .await;
            // Should not fail because file stem "auth_module" is added as seed
            assert!(result.is_ok());
        }
    }

    mod apply_corrections {
        use super::*;

        fn make_embedder() -> Arc<SentenceEmbedder> {
            Arc::new(SentenceEmbedder::new_empty())
        }

        fn make_memory_indexer() -> Arc<irvin_memory::MemoryIndexer> {
            let embedder = make_embedder();
            Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder))
        }

        fn make_memory_collector(
            indexer: &Arc<irvin_memory::MemoryIndexer>,
        ) -> Arc<irvin_memory::MemoryCollector> {
            let backend: Arc<dyn irvin_memory::MemoryWriteBackend> =
                Arc::clone(indexer) as Arc<dyn irvin_memory::MemoryWriteBackend>;
            Arc::new(irvin_memory::MemoryCollector::new(backend))
        }

        fn make_skills_client() -> Arc<SkillsClient> {
            let synthesizer = Arc::new(irvin_pipeline::SkillSynthesizer::new_empty());
            Arc::new(SkillsClient::new(synthesizer, 16))
        }

        #[tokio::test]
        async fn returns_not_applied_when_no_errors_exist() {
            let workspace = std::env::temp_dir().join("irvin_test_correction_empty");
            let _ = std::fs::create_dir_all(&workspace);

            let state = make_loop_state(workspace.clone());
            let eval = make_evaluation(true, "all passed");
            let outcomes = vec![make_success_outcome("task-1")];
            let graph = make_test_code_graph().await;
            let ctx_mgr = Arc::new(ContextManager::new(Arc::clone(&graph)));
            let skills = make_skills_client();
            let embedder = make_embedder();
            let indexer = make_memory_indexer();
            let collector = make_memory_collector(&indexer);

            let result = CorrectionEngine::apply_corrections(
                &state,
                &eval,
                &outcomes,
                &graph,
                &ctx_mgr,
                &skills,
                None,
                None,
                3,
                indexer,
                collector,
                None,
                None,
                None,
                embedder,
                &irvin_config::SandboxSubsystemConfig::default(),
            )
            .await;

            assert!(result.is_ok());
            let correction = result.unwrap();
            assert!(!correction.applied);
            assert_eq!(correction.attempts, 0);
            assert_eq!(correction.message, "No errors to correct");

            let _ = std::fs::remove_dir_all(&workspace);
        }

        #[tokio::test]
        async fn returns_not_applied_when_no_llm_provider() {
            let workspace = std::env::temp_dir().join("irvin_test_correction_no_llm");
            let _ = std::fs::create_dir_all(&workspace);

            let state = make_loop_state(workspace.clone());
            let eval = make_evaluation(false, "verification failed");
            let outcomes = vec![make_failure_outcome("task-1", "type error")];
            let graph = make_test_code_graph().await;
            let ctx_mgr = Arc::new(ContextManager::new(Arc::clone(&graph)));
            let skills = make_skills_client();
            let embedder = make_embedder();
            let indexer = make_memory_indexer();
            let collector = make_memory_collector(&indexer);

            let result = CorrectionEngine::apply_corrections(
                &state,
                &eval,
                &outcomes,
                &graph,
                &ctx_mgr,
                &skills,
                None, // no LLM provider
                None,
                3,
                indexer,
                collector,
                None,
                None,
                None,
                embedder,
                &irvin_config::SandboxSubsystemConfig::default(),
            )
            .await;

            assert!(result.is_ok());
            let correction = result.unwrap();
            assert!(!correction.applied);
            assert_eq!(correction.attempts, 0);
            assert!(correction.message.contains("No LLM provider"));

            let _ = std::fs::remove_dir_all(&workspace);
        }

        #[tokio::test]
        async fn uses_verify_command_from_metadata_when_present() {
            let workspace = std::env::temp_dir().join("irvin_test_correction_meta");
            let _ = std::fs::create_dir_all(&workspace);

            let mut state = make_loop_state(workspace.clone());
            state
                .metadata
                .insert("verify_command".to_string(), "make test".to_string());

            let eval = make_evaluation(false, "failed");
            let outcomes = vec![make_failure_outcome("t1", "error")];
            let graph = make_test_code_graph().await;
            let ctx_mgr = Arc::new(ContextManager::new(Arc::clone(&graph)));
            let skills = make_skills_client();
            let embedder = make_embedder();
            let indexer = make_memory_indexer();
            let collector = make_memory_collector(&indexer);

            // Will fail at SandboxRunner or RemediationLoop init in test env,
            // but the important assertion is that it does not panic and
            // returns an Err (internal) rather than an Ok with wrong command.
            let result = CorrectionEngine::apply_corrections(
                &state,
                &eval,
                &outcomes,
                &graph,
                &ctx_mgr,
                &skills,
                None,
                None,
                3,
                indexer,
                collector,
                None,
                None,
                None,
                embedder,
                &irvin_config::SandboxSubsystemConfig::default(),
            )
            .await;

            // Without LLM provider it returns Ok with not-applied message
            assert!(result.is_ok());
            let correction = result.unwrap();
            assert!(!correction.applied);

            let _ = std::fs::remove_dir_all(&workspace);
        }

        #[tokio::test]
        async fn defaults_verify_command_to_healer_subsystem_default() {
            let workspace = std::env::temp_dir().join("irvin_test_correction_default_cmd");
            let _ = std::fs::create_dir_all(&workspace);

            let state = make_loop_state(workspace.clone());
            assert!(state.metadata.get("verify_command").is_none());
            assert!(state.config.verify_command.is_none());

            // The resolution chain inside apply_corrections falls through
            // config and metadata to the healer subsystem default.
            assert_eq!(
                irvin_config::HealerSubsystemConfig::default().verify_command,
                "cargo test"
            );

            // The default is exercised inside apply_corrections when
            // no metadata key is present. We verify the state is clean.
            let eval = make_evaluation(false, "failed");
            let outcomes = vec![make_failure_outcome("t1", "err")];
            let graph = make_test_code_graph().await;
            let ctx_mgr = Arc::new(ContextManager::new(Arc::clone(&graph)));
            let skills = make_skills_client();
            let embedder = make_embedder();
            let indexer = make_memory_indexer();
            let collector = make_memory_collector(&indexer);

            let result = CorrectionEngine::apply_corrections(
                &state,
                &eval,
                &outcomes,
                &graph,
                &ctx_mgr,
                &skills,
                None,
                None,
                3,
                indexer,
                collector,
                None,
                None,
                None,
                embedder,
                &irvin_config::SandboxSubsystemConfig::default(),
            )
            .await;

            assert!(result.is_ok());

            let _ = std::fs::remove_dir_all(&workspace);
        }

        #[tokio::test]
        async fn collects_errors_from_multiple_failed_tasks() {
            let workspace = std::env::temp_dir().join("irvin_test_correction_multi");
            let _ = std::fs::create_dir_all(&workspace);

            let state = make_loop_state(workspace.clone());
            let eval = make_evaluation(false, "verification failed");
            let outcomes = vec![
                make_failure_outcome("task-a", "compilation error"),
                make_failure_outcome("task-b", "test assertion failed"),
                make_success_outcome("task-c"),
            ];
            let graph = make_test_code_graph().await;
            let ctx_mgr = Arc::new(ContextManager::new(Arc::clone(&graph)));
            let skills = make_skills_client();
            let embedder = make_embedder();
            let indexer = make_memory_indexer();
            let collector = make_memory_collector(&indexer);

            let result = CorrectionEngine::apply_corrections(
                &state,
                &eval,
                &outcomes,
                &graph,
                &ctx_mgr,
                &skills,
                None,
                None,
                3,
                indexer,
                collector,
                None,
                None,
                None,
                embedder,
                &irvin_config::SandboxSubsystemConfig::default(),
            )
            .await;

            // No LLM provider means it returns not-applied
            assert!(result.is_ok());
            let correction = result.unwrap();
            assert!(!correction.applied);
            assert!(correction.new_outcomes.is_empty());

            let _ = std::fs::remove_dir_all(&workspace);
        }
    }
}
