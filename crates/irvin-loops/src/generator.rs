//! Plan generation for autonomous loop iterations.
//!
//! This module is responsible for producing the execution plan that drives
//! each iteration of an autonomous loop. It combines three sources of
//! context to inform plan generation: the enriched goal (which includes
//! iteration history and scoring feedback), relevant memories retrieved
//! from long-term storage, and structurally relevant files discovered
//! through the code graph. When an LLM provider is available the module
//! attempts to generate a plan through structured prompting; if that fails
//! or no provider is configured it falls back to a deterministic heuristic
//! planner backed by the irvin-planner crate.
//!
//! The generated plan is always validated for structural correctness
//! (no missing dependencies, no cycles) and topologically ordered before
//! being returned to the orchestrator.

use super::types::LoopState;
use irvin_context::ContextManager;
use irvin_memory::MemoryRetriever;
use irvin_planner::types::{Plan, Task, TaskKind};
use irvin_planner::Planner;
use irvin_providers::traits::{ChatOptions, LLMProvider, Message};
use irvin_core::{IrvinError, Result};
use irvin_graph::CodeGraph;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::{info, warn};

/// Stateless generator that produces execution plans for loop iterations.
///
/// All methods are associated functions because the generator carries no
/// internal state between invocations. Every piece of context it needs is
/// supplied by the caller through the loop state, code graph, memory
/// retriever, and optional LLM provider.
#[derive(Debug)]
pub struct TaskGenerator;

/// Internal deserialization target for the JSON structure returned by the
/// LLM when generating a plan. This type is never exposed outside the
/// module and exists solely to bridge the LLM text output into the typed
/// plan representation.
#[derive(Debug, Deserialize)]
struct LLMPlan {
    tasks: Vec<LLMTask>,
}

/// A single task entry within the LLM-generated plan JSON. Dependencies
/// are expressed as positional indices into the task array, which are
/// resolved to concrete task identifiers during conversion.
#[derive(Debug, Deserialize)]
struct LLMTask {
    description: String,
    kind: LLMTaskKind,
    #[serde(default)]
    dependencies: Vec<usize>,
}

/// Tagged union representing the kind of operation an LLM-generated task
/// performs. The serde representation expects a JSON object with a "type"
/// discriminator and a "data" payload, matching the schema described in
/// the generation prompt.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", content = "data")]
enum LLMTaskKind {
    GitBranch { name: String },
    EditFile { file_path: String, description: String },
    Refactor { args: String, auto_apply: bool },
    Verify { timeout_seconds: Option<u32> },
    Fix { max_attempts: u32 },
    GitCommit { message: String },
}

impl TaskGenerator {
    /// Generates an execution plan for the current loop iteration.
    ///
    /// The method first enriches the goal with iteration history, retrieves
    /// relevant memories, and discovers structurally relevant files through
    /// the code graph. If an LLM provider is available it attempts
    /// LLM-based plan generation; on failure or absence of a provider it
    /// falls back to the deterministic heuristic planner. The returned plan
    /// is always validated and topologically ordered.
    ///
    /// The context_manager parameter is reserved for future use in
    /// file-level context enrichment and is currently unused.
    pub async fn generate_tasks(
        state: &LoopState,
        code_graph: &Arc<CodeGraph>,
        _context_manager: &Arc<ContextManager>,
        memory_retriever: &Arc<MemoryRetriever>,
        llm_provider: Option<&Arc<dyn LLMProvider>>,
        skill_synthesizer: Option<Arc<irvin_pipeline::SkillSynthesizer>>,
    ) -> Result<Plan> {
        let iteration = state.current_iteration + 1;
        info!(loop_id = %state.id, iteration, "Generating plan");

        let enriched = Self::build_enriched_goal(state);
        let memories = Self::retrieve_memories(&state.goal, memory_retriever).await;
        let relevant_files = Self::find_relevant_files(&state.goal, code_graph).await;

        let plan = if let Some(provider) = llm_provider {
            match Self::generate_with_llm(&enriched, &relevant_files, &memories, provider).await {
                Ok(p) => {
                    info!("Plan generated via LLM");
                    p
                }
                Err(e) => {
                    warn!("LLM generation failed: {}, falling back", e);
                    Self::generate_heuristic(&enriched, code_graph, skill_synthesizer.clone())
                        .await?
                }
            }
        } else {
            Self::generate_heuristic(&enriched, code_graph, skill_synthesizer).await?
        };

        Ok(plan)
    }

    /// Builds an enriched goal string that includes the iteration counter,
    /// the original goal, a summary of previous iteration outcomes, and
    /// directional guidance based on the best score achieved so far. This
    /// context helps the LLM or heuristic planner make informed decisions
    /// about what approach to take next.
    fn build_enriched_goal(state: &LoopState) -> String {
        let mut s = format!(
            "[Iteration {}/{}] {}\n\n",
            state.current_iteration + 1,
            state.max_iterations,
            state.goal
        );
        if !state.history.is_empty() {
            s.push_str("## Previous Iterations\n");
            let start = state.history.len().saturating_sub(3);
            for r in &state.history[start..] {
                s.push_str(&format!(
                    "### Iteration {} (score: {}/100)\n",
                    r.iteration, r.score
                ));
                let failed: Vec<_> = r.outcomes.iter().filter(|o| !o.success).collect();
                if !failed.is_empty() {
                    s.push_str("Failed tasks:\n");
                    for o in failed.iter().take(5) {
                        let err = o.error.as_deref().unwrap_or("unknown");
                        s.push_str(&format!("- {}: {}\n", o.task_id, &err[..err.len().min(120)]));
                    }
                }
            }
            let best = state.best_score();
            if best > 0 {
                s.push_str(&format!("Best score: {}/100. ", best));
                s.push_str(if best >= state.config.evaluation_threshold {
                    "Refine and finalize.\n"
                } else {
                    "Try a different approach.\n"
                });
            }
        }
        s
    }

    /// Retrieves up to five relevant memories from long-term storage that
    /// match the loop goal. Memories are formatted with their priority
    /// level for inclusion in the generation prompt. Failures during
    /// retrieval are logged and result in an empty list rather than
    /// aborting plan generation.
    async fn retrieve_memories(goal: &str, retriever: &Arc<MemoryRetriever>) -> Vec<String> {
        if retriever.count() == 0 {
            return Vec::new();
        }
        match retriever.search(goal, None, &[], 5).await {
            Ok(ms) => ms
                .iter()
                .map(|m| format!("[{}] {}", m.priority, m.content))
                .collect(),
            Err(e) => {
                warn!("Memory retrieval failed: {}", e);
                Vec::new()
            }
        }
    }

    /// Discovers files relevant to the loop goal by extracting keywords
    /// and querying the code graph for associated file nodes. Keywords are
    /// words of at least three characters taken from the goal text. The
    /// result is sorted and truncated to fifteen entries to keep the
    /// generation prompt bounded.
    async fn find_relevant_files(goal: &str, graph: &Arc<CodeGraph>) -> Vec<String> {
        let keywords: Vec<&str> = goal
            .split_whitespace()
            .filter(|w| w.len() >= 3)
            .take(10)
            .collect();
        let mut files = std::collections::HashSet::new();
        for kw in keywords {
            if let Ok(sub) = graph.get_relevant_subgraph(&[kw.to_string()], 1, false).await {
                for idx in sub.node_indices() {
                    let node = &sub[idx];
                    if !node.file_path.is_empty() {
                        files.insert(node.file_path.clone());
                    }
                }
            }
        }
        let mut r: Vec<_> = files.into_iter().collect();
        r.sort();
        r.truncate(15);
        r
    }

    /// Generates a plan by prompting the LLM with the enriched goal,
    /// relevant files, and user preference memories. The LLM is expected
    /// to return a JSON object matching the LLMPlan schema. On successful
    /// parsing the response is converted into a validated internal plan.
    async fn generate_with_llm(
        enriched: &str,
        files: &[String],
        memories: &[String],
        provider: &Arc<dyn LLMProvider>,
    ) -> Result<Plan> {
        let mut prompt = String::with_capacity(4096);
        prompt.push_str("You are an expert software engineer planning an autonomous task.\n\n");
        prompt.push_str(enriched);
        if !files.is_empty() {
            prompt.push_str("\n## Relevant Files\n");
            for f in files {
                prompt.push_str(&format!("- `{}`\n", f));
            }
        }
        if !memories.is_empty() {
            prompt.push_str("\n## User Preferences\n");
            for m in memories {
                prompt.push_str(&format!("- {}\n", m));
            }
        }
        prompt.push_str("\nGenerate a JSON plan. Output ONLY:\n");
        prompt.push_str("{\"tasks\":[{\"description\":\"...\",\"kind\":{\"type\":\"EditFile\",\"data\":{\"file_path\":\"...\",\"description\":\"...\"}},\"dependencies\":[]}]}\n");
        prompt.push_str(
            "Available types: GitBranch, EditFile, Refactor, Verify, Fix, GitCommit.\n",
        );

        let msg = Message::user(prompt);
        let options = ChatOptions::deterministic().with_max_tokens(4096);
        let response = provider
            .chat(&[msg], &options)
            .await
            .map_err(|e| IrvinError::inference(format!("LLM chat failed: {}", e)))?;
        let text = response.text();

        let llm_plan = Self::parse_llm_plan(text)?;
        Self::convert_llm_plan(llm_plan, enriched)
    }

    /// Parses the raw LLM response text into a typed LLMPlan structure.
    /// The method first extracts the JSON object from the response (which
    /// may be wrapped in markdown or prose) and then deserializes it.
    fn parse_llm_plan(response: &str) -> Result<LLMPlan> {
        let json_str = Self::extract_json(response)?;
        serde_json::from_str(json_str)
            .map_err(|e| IrvinError::inference(format!("LLM plan parse error: {}", e)))
    }

    /// Extracts a JSON object from an LLM response that may contain
    /// surrounding prose or markdown code fences. The method looks for
    /// the first opening brace and the last closing brace and returns the
    /// substring between them. Returns an error if no JSON object
    /// boundaries are found.
    fn extract_json(response: &str) -> Result<&str> {
        let trimmed = response.trim();
        if trimmed.starts_with('{') {
            return Ok(trimmed);
        }
        if let Some(start) = trimmed.find('{') {
            if let Some(end) = trimmed.rfind('}') {
                if start < end {
                    return Ok(&trimmed[start..=end]);
                }
            }
        }
        Err(IrvinError::inference(
            "No JSON object found in LLM response",
        ))
    }

    /// Converts a parsed LLM plan into the internal Plan representation.
    /// Task dependencies expressed as positional indices are resolved to
    /// concrete task identifiers. The resulting plan is validated for
    /// structural integrity and topologically ordered before being returned.
    fn convert_llm_plan(llm: LLMPlan, goal: &str) -> Result<Plan> {
        let mut plan = Plan::new(goal.to_string());
        let mut id_map: std::collections::HashMap<usize, String> =
            std::collections::HashMap::new();

        for (idx, t) in llm.tasks.iter().enumerate() {
            let kind = match &t.kind {
                LLMTaskKind::GitBranch { name } => TaskKind::GitBranch {
                    name: name.clone(),
                },
                LLMTaskKind::EditFile {
                    file_path,
                    description,
                } => TaskKind::EditFile {
                    file_path: PathBuf::from(file_path),
                    description: description.clone(),
                },
                LLMTaskKind::Refactor { args, auto_apply } => TaskKind::Refactor {
                    args: args.clone(),
                    auto_apply: *auto_apply,
                },
                LLMTaskKind::Verify { timeout_seconds } => TaskKind::Verify {
                    timeout_seconds: *timeout_seconds,
                },
                LLMTaskKind::Fix { max_attempts } => TaskKind::Fix {
                    max_attempts: *max_attempts,
                },
                LLMTaskKind::GitCommit { message } => TaskKind::GitCommit {
                    message: message.clone(),
                },
            };
            let task = Task::new(t.description.clone(), kind, vec![]);
            id_map.insert(idx, task.id.clone());
            plan.add_task(task);
        }

        for (idx, t) in llm.tasks.iter().enumerate() {
            if let Some(id) = id_map.get(&idx) {
                if let Some(task) = plan.tasks.get_mut(id) {
                    for dep_idx in &t.dependencies {
                        if let Some(dep_id) = id_map.get(dep_idx) {
                            task.dependencies.push(dep_id.clone());
                        }
                    }
                }
            }
        }

        plan.validate()
            .map_err(|e| IrvinError::validation(format!("Plan invalid: {}", e)))?;
        plan.compute_topological_order()
            .map_err(|e| IrvinError::validation(format!("Topological order failed: {}", e)))?;
        Ok(plan)
    }

    /// Falls back to the deterministic heuristic planner when no LLM
    /// provider is available or LLM generation has failed. The heuristic
    /// planner uses the code graph and optional skill synthesizer to
    /// produce a reasonable plan based on the enriched goal text.
    async fn generate_heuristic(
        goal: &str,
        code_graph: &Arc<CodeGraph>,
        skill_synthesizer: Option<Arc<irvin_pipeline::SkillSynthesizer>>,
    ) -> Result<Plan> {
        let planner = Planner::new(Arc::clone(code_graph), skill_synthesizer);
        planner
            .generate_plan(goal)
            .await
            .map_err(|e| IrvinError::internal(format!("Plan generation failed: {}", e)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{IterationRecord, LoopConfig, TaskOutcome};

    fn make_loop_state(goal: &str) -> LoopState {
        LoopState::new(
            goal.to_string(),
            LoopConfig::default(),
            PathBuf::from("/tmp/test_workspace"),
        )
    }

    fn make_iteration_record(iteration: usize, score: u8) -> IterationRecord {
        IterationRecord {
            iteration,
            plan_id: format!("plan_{}", iteration),
            outcomes: Vec::new(),
            verification_output: String::new(),
            integrity_score: 0.9,
            score,
            timestamp_start: 1000,
            timestamp_end: 2000,
            llm_tokens_used: 500,
            files_changed: Vec::new(),
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: false,
            rollback_successful: None,
        }
    }

    fn make_failed_outcome(task_id: &str, error: &str) -> TaskOutcome {
        TaskOutcome::failure(task_id.to_string(), error.to_string(), 100)
    }

    mod extract_json {
        use super::*;

        #[test]
        fn extracts_direct_json_object() {
            let r = r#"{"tasks":[]}"#;
            let result = TaskGenerator::extract_json(r);
            assert!(result.is_ok());
            assert_eq!(result.unwrap(), r#"{"tasks":[]}"#);
        }

        #[test]
        fn extracts_json_from_markdown_code_fence() {
            let r = "Plan:\n```json\n{\"tasks\":[]}\n```";
            let j = TaskGenerator::extract_json(r).unwrap();
            assert!(j.starts_with('{'));
            assert!(j.ends_with('}'));
            assert!(j.contains("tasks"));
        }

        #[test]
        fn extracts_json_from_surrounding_prose() {
            let r = "Here is the plan you requested:\n{\"tasks\":[{\"description\":\"test\"}]}\nDone.";
            let j = TaskGenerator::extract_json(r).unwrap();
            assert!(j.starts_with('{'));
            assert!(j.ends_with('}'));
        }

        #[test]
        fn extracts_nested_json_correctly() {
            let r = r#"Some text {"tasks":[{"kind":{"type":"Fix","data":{"max_attempts":3}}}]} more text"#;
            let j = TaskGenerator::extract_json(r).unwrap();
            assert!(j.contains("max_attempts"));
        }

        #[test]
        fn returns_error_for_no_json() {
            let r = "I cannot generate a plan for this request.";
            let result = TaskGenerator::extract_json(r);
            assert!(result.is_err());
        }

        #[test]
        fn returns_error_for_empty_string() {
            let result = TaskGenerator::extract_json("");
            assert!(result.is_err());
        }

        #[test]
        fn returns_error_for_whitespace_only() {
            let result = TaskGenerator::extract_json("   \n  \n  ");
            assert!(result.is_err());
        }

        #[test]
        fn handles_json_with_leading_whitespace() {
            let r = "  \n  {\"tasks\":[]}  \n";
            let j = TaskGenerator::extract_json(r).unwrap();
            assert!(j.starts_with('{'));
        }

        #[test]
        fn handles_multiple_braces_takes_outermost() {
            let r = r#"{"tasks":[{"kind":{"type":"Fix","data":{"max_attempts":3}}}]}"#;
            let j = TaskGenerator::extract_json(r).unwrap();
            assert_eq!(j, r);
        }
    }

    mod parse_llm_plan {
        use super::*;

        #[test]
        fn parses_valid_plan_with_edit_file() {
            let json = r#"{
                "tasks": [
                    {
                        "description": "Edit the auth module",
                        "kind": {
                            "type": "EditFile",
                            "data": {
                                "file_path": "src/auth.rs",
                                "description": "Add token validation"
                            }
                        },
                        "dependencies": []
                    }
                ]
            }"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_ok());
            let plan = result.unwrap();
            assert_eq!(plan.tasks.len(), 1);
            assert_eq!(plan.tasks[0].description, "Edit the auth module");
        }

        #[test]
        fn parses_plan_with_git_branch() {
            let json = r#"{
                "tasks": [
                    {
                        "description": "Create feature branch",
                        "kind": {
                            "type": "GitBranch",
                            "data": { "name": "feature/auth" }
                        },
                        "dependencies": []
                    }
                ]
            }"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_ok());
            assert_eq!(result.unwrap().tasks.len(), 1);
        }

        #[test]
        fn parses_plan_with_verify_task() {
            let json = r#"{
                "tasks": [
                    {
                        "description": "Run tests",
                        "kind": {
                            "type": "Verify",
                            "data": { "timeout_seconds": 120 }
                        },
                        "dependencies": []
                    }
                ]
            }"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_ok());
        }

        #[test]
        fn parses_plan_with_fix_task() {
            let json = r#"{
                "tasks": [
                    {
                        "description": "Fix compilation errors",
                        "kind": {
                            "type": "Fix",
                            "data": { "max_attempts": 5 }
                        },
                        "dependencies": []
                    }
                ]
            }"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_ok());
        }

        #[test]
        fn parses_plan_with_refactor_task() {
            let json = r#"{
                "tasks": [
                    {
                        "description": "Refactor auth module",
                        "kind": {
                            "type": "Refactor",
                            "data": { "args": "rename extract_token", "auto_apply": true }
                        },
                        "dependencies": []
                    }
                ]
            }"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_ok());
        }

        #[test]
        fn parses_plan_with_git_commit() {
            let json = r#"{
                "tasks": [
                    {
                        "description": "Commit changes",
                        "kind": {
                            "type": "GitCommit",
                            "data": { "message": "feat: add auth" }
                        },
                        "dependencies": []
                    }
                ]
            }"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_ok());
        }

        #[test]
        fn parses_plan_with_dependencies() {
            let json = r#"{
                "tasks": [
                    {
                        "description": "Create branch",
                        "kind": { "type": "GitBranch", "data": { "name": "feat" } },
                        "dependencies": []
                    },
                    {
                        "description": "Edit file",
                        "kind": {
                            "type": "EditFile",
                            "data": { "file_path": "src/main.rs", "description": "fix" }
                        },
                        "dependencies": [0]
                    }
                ]
            }"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_ok());
            let plan = result.unwrap();
            assert_eq!(plan.tasks.len(), 2);
            assert_eq!(plan.tasks[1].dependencies.len(), 1);
        }

        #[test]
        fn parses_empty_tasks_array() {
            let json = r#"{"tasks":[]}"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_ok());
            assert!(result.unwrap().tasks.is_empty());
        }

        #[test]
        fn fails_on_invalid_json() {
            let result = TaskGenerator::parse_llm_plan("not json at all");
            assert!(result.is_err());
        }

        #[test]
        fn fails_on_malformed_task_kind() {
            let json = r#"{"tasks":[{"description":"x","kind":{"type":"Unknown","data":{}}}]}"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_err());
        }

        #[test]
        fn fails_on_missing_description() {
            let json = r#"{"tasks":[{"kind":{"type":"Fix","data":{"max_attempts":3}}}]}"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_err());
        }

        #[test]
        fn handles_missing_dependencies_field_as_empty() {
            let json = r#"{
                "tasks": [
                    {
                        "description": "Fix stuff",
                        "kind": { "type": "Fix", "data": { "max_attempts": 2 } }
                    }
                ]
            }"#;
            let result = TaskGenerator::parse_llm_plan(json);
            assert!(result.is_ok());
            assert!(result.unwrap().tasks[0].dependencies.is_empty());
        }
    }

    mod convert_llm_plan {
        use super::*;

        fn make_llm_plan(tasks: Vec<LLMTask>) -> LLMPlan {
            LLMPlan { tasks }
        }

        fn make_task(desc: &str, kind: LLMTaskKind, deps: Vec<usize>) -> LLMTask {
            LLMTask {
                description: desc.to_string(),
                kind,
                dependencies: deps,
            }
        }

        #[test]
        fn converts_single_edit_file_task() {
            let plan = make_llm_plan(vec![make_task(
                "Edit auth",
                LLMTaskKind::EditFile {
                    file_path: "src/auth.rs".to_string(),
                    description: "Add validation".to_string(),
                },
                vec![],
            )]);
            let result = TaskGenerator::convert_llm_plan(plan, "Fix auth");
            assert!(result.is_ok());
            let p = result.unwrap();
            assert_eq!(p.total_tasks, 1);
            assert_eq!(p.goal, "Fix auth");
        }

        #[test]
        fn converts_multiple_tasks_with_dependencies() {
            let plan = make_llm_plan(vec![
                make_task(
                    "Create branch",
                    LLMTaskKind::GitBranch {
                        name: "feature/x".to_string(),
                    },
                    vec![],
                ),
                make_task(
                    "Edit file",
                    LLMTaskKind::EditFile {
                        file_path: "src/lib.rs".to_string(),
                        description: "Implement feature".to_string(),
                    },
                    vec![0],
                ),
                make_task(
                    "Verify",
                    LLMTaskKind::Verify {
                        timeout_seconds: Some(60),
                    },
                    vec![1],
                ),
            ]);
            let result = TaskGenerator::convert_llm_plan(plan, "Implement feature X");
            assert!(result.is_ok());
            let p = result.unwrap();
            assert_eq!(p.total_tasks, 3);
            assert!(!p.execution_order.is_empty());
        }

        #[test]
        fn converts_all_task_kinds() {
            let plan = make_llm_plan(vec![
                make_task(
                    "Branch",
                    LLMTaskKind::GitBranch {
                        name: "b".to_string(),
                    },
                    vec![],
                ),
                make_task(
                    "Edit",
                    LLMTaskKind::EditFile {
                        file_path: "f.rs".to_string(),
                        description: "d".to_string(),
                    },
                    vec![0],
                ),
                make_task(
                    "Refactor",
                    LLMTaskKind::Refactor {
                        args: "rename foo".to_string(),
                        auto_apply: true,
                    },
                    vec![1],
                ),
                make_task(
                    "Verify",
                    LLMTaskKind::Verify {
                        timeout_seconds: None,
                    },
                    vec![2],
                ),
                make_task("Fix", LLMTaskKind::Fix { max_attempts: 3 }, vec![3]),
                make_task(
                    "Commit",
                    LLMTaskKind::GitCommit {
                        message: "done".to_string(),
                    },
                    vec![4],
                ),
            ]);
            let result = TaskGenerator::convert_llm_plan(plan, "Full pipeline");
            assert!(result.is_ok());
            assert_eq!(result.unwrap().total_tasks, 6);
        }

        #[test]
        fn ignores_out_of_bounds_dependency_indices() {
            let plan = make_llm_plan(vec![make_task(
                "Task with bad dep",
                LLMTaskKind::Fix { max_attempts: 1 },
                vec![99],
            )]);
            let result = TaskGenerator::convert_llm_plan(plan, "Test");
            assert!(result.is_ok());
            let p = result.unwrap();
            assert!(p.tasks.values().all(|t| t.dependencies.is_empty()));
        }

        #[test]
        fn produces_valid_topological_order() {
            let plan = make_llm_plan(vec![
                make_task("A", LLMTaskKind::Fix { max_attempts: 1 }, vec![]),
                make_task("B", LLMTaskKind::Fix { max_attempts: 1 }, vec![0]),
                make_task("C", LLMTaskKind::Fix { max_attempts: 1 }, vec![0, 1]),
            ]);
            let result = TaskGenerator::convert_llm_plan(plan, "DAG test");
            assert!(result.is_ok());
            let p = result.unwrap();
            assert_eq!(p.execution_order.len(), 3);
        }

        #[test]
        fn empty_tasks_produces_valid_plan() {
            let plan = make_llm_plan(vec![]);
            let result = TaskGenerator::convert_llm_plan(plan, "Empty");
            assert!(result.is_ok());
            assert_eq!(result.unwrap().total_tasks, 0);
        }
    }

    mod build_enriched_goal {
        use super::*;

        #[test]
        fn includes_iteration_counter_and_goal() {
            let state = make_loop_state("Implement JWT auth");
            let enriched = TaskGenerator::build_enriched_goal(&state);
            assert!(enriched.contains("[Iteration 1/"));
            assert!(enriched.contains("Implement JWT auth"));
        }

        #[test]
        fn includes_history_when_present() {
            let mut state = make_loop_state("Fix the bug");
            state.history.push(make_iteration_record(1, 45));
            state.current_iteration = 1;
            let enriched = TaskGenerator::build_enriched_goal(&state);
            assert!(enriched.contains("## Previous Iterations"));
            assert!(enriched.contains("Iteration 1 (score: 45/100)"));
        }

        #[test]
        fn includes_failed_tasks_from_history() {
            let mut state = make_loop_state("Fix compilation");
            let mut record = make_iteration_record(1, 30);
            record.outcomes.push(make_failed_outcome(
                "task-1",
                "compilation error: unresolved import",
            ));
            state.history.push(record);
            state.current_iteration = 1;
            let enriched = TaskGenerator::build_enriched_goal(&state);
            assert!(enriched.contains("Failed tasks:"));
            assert!(enriched.contains("task-1"));
            assert!(enriched.contains("compilation error"));
        }

        #[test]
        fn limits_history_to_last_three_iterations() {
            let mut state = make_loop_state("Long running task");
            for i in 1..=6 {
                state.history.push(make_iteration_record(i, 50));
            }
            state.current_iteration = 6;
            let enriched = TaskGenerator::build_enriched_goal(&state);
            assert!(enriched.contains("Iteration 4"));
            assert!(enriched.contains("Iteration 5"));
            assert!(enriched.contains("Iteration 6"));
            assert!(!enriched.contains("Iteration 1 ("));
            assert!(!enriched.contains("Iteration 2 ("));
            assert!(!enriched.contains("Iteration 3 ("));
        }

        #[test]
        fn suggests_finalize_when_threshold_reached() {
            let mut state = make_loop_state("Complete the feature");
            state.history.push(make_iteration_record(1, 90));
            state.current_iteration = 1;
            let enriched = TaskGenerator::build_enriched_goal(&state);
            assert!(enriched.contains("Refine and finalize"));
        }

        #[test]
        fn suggests_different_approach_below_threshold() {
            let mut state = make_loop_state("Complete the feature");
            state.history.push(make_iteration_record(1, 40));
            state.current_iteration = 1;
            let enriched = TaskGenerator::build_enriched_goal(&state);
            assert!(enriched.contains("Try a different approach"));
        }

        #[test]
        fn no_history_section_when_empty() {
            let state = make_loop_state("Fresh start");
            let enriched = TaskGenerator::build_enriched_goal(&state);
            assert!(!enriched.contains("## Previous Iterations"));
        }

        #[test]
        fn truncates_long_error_messages() {
            let mut state = make_loop_state("Fix stuff");
            let mut record = make_iteration_record(1, 20);
            let long_error = "x".repeat(200);
            record
                .outcomes
                .push(make_failed_outcome("task-long", &long_error));
            state.history.push(record);
            state.current_iteration = 1;
            let enriched = TaskGenerator::build_enriched_goal(&state);
            let task_line = enriched
                .lines()
                .find(|l| l.contains("task-long"))
                .unwrap();
            assert!(task_line.len() < 200);
        }

        #[test]
        fn limits_failed_tasks_display_to_five() {
            let mut state = make_loop_state("Many failures");
            let mut record = make_iteration_record(1, 10);
            for i in 0..8 {
                record
                    .outcomes
                    .push(make_failed_outcome(&format!("task-{}", i), "error"));
            }
            state.history.push(record);
            state.current_iteration = 1;
            let enriched = TaskGenerator::build_enriched_goal(&state);
            let failed_lines: Vec<&str> = enriched
                .lines()
                .filter(|l| l.starts_with("- task-"))
                .collect();
            assert_eq!(failed_lines.len(), 5);
        }
    }

    mod find_relevant_files {
        use super::*;
        use irvin_storage::MemoryBackend;

        async fn make_code_graph() -> Arc<CodeGraph> {
            let storage: Arc<dyn irvin_core::traits::StorageBackend> =
                Arc::new(MemoryBackend::new("test_generator"));
            Arc::new(
                CodeGraph::new(storage, PathBuf::from("/tmp/test"), "test_generator")
                    .await
                    .expect("code graph creation must succeed"),
            )
        }

        #[tokio::test]
        async fn returns_empty_for_empty_graph() {
            let graph = make_code_graph().await;
            let files = TaskGenerator::find_relevant_files("implement authentication", &graph).await;
            assert!(files.is_empty());
        }

        #[tokio::test]
        async fn returns_empty_for_short_keywords_only() {
            let graph = make_code_graph().await;
            let files = TaskGenerator::find_relevant_files("do it", &graph).await;
            assert!(files.is_empty());
        }

        #[tokio::test]
        async fn truncates_results_to_fifteen() {
            let graph = make_code_graph().await;
            let goal = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau";
            let files = TaskGenerator::find_relevant_files(goal, &graph).await;
            assert!(files.len() <= 15);
        }

        #[tokio::test]
        async fn results_are_sorted() {
            let graph = make_code_graph().await;
            let files = TaskGenerator::find_relevant_files("test module function", &graph).await;
            let mut sorted = files.clone();
            sorted.sort();
            assert_eq!(files, sorted);
        }
    }

    mod generate_heuristic {
        use super::*;
        use irvin_storage::MemoryBackend;

        async fn make_code_graph() -> Arc<CodeGraph> {
            let storage: Arc<dyn irvin_core::traits::StorageBackend> =
                Arc::new(MemoryBackend::new("test_generator_heuristic"));
            Arc::new(
                CodeGraph::new(
                    storage,
                    PathBuf::from("/tmp/test"),
                    "test_generator_heuristic",
                )
                .await
                .expect("code graph creation must succeed"),
            )
        }

        #[tokio::test]
        async fn generates_plan_without_skill_synthesizer() {
            let graph = make_code_graph().await;
            let result = TaskGenerator::generate_heuristic("Fix the login bug", &graph, None).await;
            assert!(result.is_ok());
        }

        #[tokio::test]
        async fn generated_plan_has_valid_structure() {
            let graph = make_code_graph().await;
            let result =
                TaskGenerator::generate_heuristic("Implement user registration", &graph, None)
                    .await;
            assert!(result.is_ok());
            let plan = result.unwrap();
            assert!(plan.validate().is_ok());
        }
    }

    mod integration {
        use super::*;
        use irvin_storage::MemoryBackend;

        async fn make_code_graph() -> Arc<CodeGraph> {
            let storage: Arc<dyn irvin_core::traits::StorageBackend> =
                Arc::new(MemoryBackend::new("test_generator_integration"));
            Arc::new(
                CodeGraph::new(
                    storage,
                    PathBuf::from("/tmp/test"),
                    "test_generator_integration",
                )
                .await
                .expect("code graph creation must succeed"),
            )
        }

        #[tokio::test]
        async fn generate_tasks_without_llm_uses_heuristic() {
            let state = make_loop_state("Add error handling to parser");
            let graph = make_code_graph().await;
            let ctx_mgr = Arc::new(ContextManager::new(Arc::clone(&graph)));
            let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
            let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder.clone()));
            let retriever = Arc::new(MemoryRetriever::new(indexer));

            let result = TaskGenerator::generate_tasks(
                &state,
                &graph,
                &ctx_mgr,
                &retriever,
                None,
                None,
            )
            .await;

            assert!(result.is_ok());
            let plan = result.unwrap();
            assert!(plan.validate().is_ok());
        }

        #[tokio::test]
        async fn generate_tasks_with_empty_history_succeeds() {
            let state = make_loop_state("Refactor the database layer");
            let graph = make_code_graph().await;
            let ctx_mgr = Arc::new(ContextManager::new(Arc::clone(&graph)));
            let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
            let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder.clone()));
            let retriever = Arc::new(MemoryRetriever::new(indexer));

            let result = TaskGenerator::generate_tasks(
                &state,
                &graph,
                &ctx_mgr,
                &retriever,
                None,
                None,
            )
            .await;

            assert!(result.is_ok());
        }

        #[tokio::test]
        async fn generate_tasks_with_history_succeeds() {
            let mut state = make_loop_state("Fix test failures");
            state.history.push(make_iteration_record(1, 55));
            state.current_iteration = 1;
            let graph = make_code_graph().await;
            let ctx_mgr = Arc::new(ContextManager::new(Arc::clone(&graph)));
            let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
            let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder.clone()));
            let retriever = Arc::new(MemoryRetriever::new(indexer));

            let result = TaskGenerator::generate_tasks(
                &state,
                &graph,
                &ctx_mgr,
                &retriever,
                None,
                None,
            )
            .await;

            assert!(result.is_ok());
        }
    }
}
